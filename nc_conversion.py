from glob import glob
import numpy as np
import xarray as xr
from pathlib import Path
import pandas as pd
import os
import sa_common
import argparse
from dask.distributed import LocalCluster, wait, as_completed
import sys
import traceback


def compress_all(nc_grids, min_dims=1):
    for var in nc_grids:
        if len(nc_grids[var].dims) >= min_dims:
            nc_grids[var].encoding["zlib"] = True
            nc_grids[var].encoding["complevel"] = 5
            nc_grids[var].encoding["contiguous"] = False
    return nc_grids



def interpolate_across_system_times(ds, SAMPLE_RATE=9600):
    # difference between the two clocks, ignoring samples with a negative ADC reading
    adc_minus_system = (ds['dt_adc'] - ds['dt_system']).where(~(ds['ADC'] < 0)).values
    # anchor points: anywhere the difference jumps by more than 3 samples, plus the first and last sample
    is_anchor = np.abs(np.diff(adc_minus_system, prepend=np.nan)) > 3 * (1.0 / SAMPLE_RATE)
    is_anchor[[0, -1]] = True
    anchor_idx = np.flatnonzero(is_anchor)
    # draw straight lines between the anchor points, and shift the times to match
    offset_curve = np.interp(np.arange(is_anchor.size), anchor_idx, adc_minus_system[anchor_idx])
    correction = offset_curve - adc_minus_system
    ds['time'] = ds.time_uncorrected - (correction * 1e9).astype('timedelta64[ns]')
    return ds


def add_other_time_vars(ds):
    ds['dt_system'] = (ds.time_uncorrected-ds.time_uncorrected[0]).astype('timedelta64[ns]').astype('f8')/1e9
    ds['dt_adc'] = (ds.pps_micro - ds.pps_micro[0]).astype('f8')/1e6
    return ds


def read_single_file(file_info, previous_filepath=None):
    data_packets = sa_common.read_SA_file(file_info['path'], previous_file=previous_filepath)
    micros, adc_reading = sa_common.decode_SA_array(data_packets)
    return micros, adc_reading


def process_file_pair(file_info_1, file_info_2, output_dir, previous_filepath=None, SAMPLE_RATE=9600):
    def estimate_start_micros(unrolled_micros):
        # estimate based on the first few packets
        first_micros = unrolled_micros[:201]
        # find time between samples
        nominal_dt = np.median(np.diff(first_micros))
        # create an array of expected start times and pick the median
        return np.median(first_micros - nominal_dt * np.arange(first_micros.size))
    # Check to see if this file has already been processed
    sensor_num = file_info_1['sensor_num']
    sensor_lat = file_info_1['lat']
    sensor_lon = file_info_1['lon']
    sensor_alt = file_info_1['alt']
    sensor_relay = file_info_1['relay']
    this_dt = file_info_1['dt']
    cpu_serial = hex(file_info_1['cpu_id'])
    fileoutname = f'SA{sensor_num}_{this_dt.strftime("%Y-%m-%d_%H-%M-%S")}.nc'
    fileoutpath = os.path.join(output_dir, fileoutname)
    if os.path.exists(fileoutpath):
        return
    # Read and decode raw data
    micros_1, adc_reading_1 = read_single_file(file_info_1, previous_filepath=previous_filepath)
    micros_2, adc_reading_2 = read_single_file(file_info_2, previous_filepath=file_info_1['path'])
    time_source = None
    if file_info_1['embedded_gps_pps'] and file_info_2['embedded_gps_pps']:
        # we have embedded PPS, exact timing info for file 1 can be dermined by interpolating between PPS rising edges in the file,
        # plus the last PPS from the previous file and the first PPS from the file
        micros_0, adc_reading_0 = read_single_file({'path' : previous_filepath}, previous_filepath=None) if previous_filepath is not None else (None, None)
        if micros_0 is not None:
            # if there's a previous file, concat all 3 files together
            unrolled_micros = sa_common.correct_micros(np.concatenate((micros_0, micros_1, micros_2)))
            adc_readings = np.concatenate((adc_reading_0, adc_reading_1, adc_reading_2))
        else:
            # otherwise just don't use the previous file, extrapolation does pretty well anyway.
            unrolled_micros = sa_common.correct_micros(np.concatenate((micros_1, micros_2)))
            adc_readings = np.concatenate((adc_reading_1, adc_reading_2))
        try:
            decode_out = sa_common.decode_lsb_metadata(unrolled_micros, adc_readings)
            sample_times, sensor_lat, sensor_lon, sensor_alt, embedded_relay, embedded_cpu = decode_out
            time_source = 'Embedded PPS and GPS in raw data least significant bit'
        except ValueError as e:
            if 'Cannot decode LSB metadata' not in str(e):
                raise e
    if time_source == 'Embedded PPS and GPS in raw data least significant bit':
        match embedded_relay:
            case 0:
                sensor_relay = 'a'
            case 1:
                sensor_relay = 'b'
            case 2:
                sensor_relay = 'c'
        cpu_serial = hex(embedded_cpu)
        if adc_reading_0 is not None:
            adc_readings = adc_readings[adc_reading_0.size:]
            sample_times = sample_times[adc_reading_0.size:]
        ds = xr.Dataset({
            'ADC': ('sample', adc_readings),
            'time': ('sample', sample_times)
        })
        file_info_1['gps_err'] = 0.0
        ds['time'].attrs['time_source'] = time_source
    else:
        sample_time_us = (1/SAMPLE_RATE) * 1e6
        # if there's no embedded GPS, then do the old fashioned time interpolation methods
        unrolled_micros = sa_common.correct_micros(np.concatenate((micros_1, micros_2)))
        # Find start micros for the two files, tolerant of rearranged packets.
        start_micros_1 = estimate_start_micros(unrolled_micros[:micros_1.size])
        start_micros_2 = estimate_start_micros(unrolled_micros[micros_1.size:])
        # The ADC clock and the system clock should be identical, so if the difference is more than 3 seconds, don't try to interpolate across that.
        if abs((start_micros_2 - start_micros_1) / 1e6 - (file_info_2['dt'] - file_info_1['dt']).total_seconds()) > 3:
            raise ValueError(f"{file_info_2['filename']} is not a continuation of {file_info_1['filename']}")
        # get indicies that sort the times (and the ADC readings) into the order they were recorded
        order = np.argsort(unrolled_micros)
        # Drop any packets recorded before the start of the first file (they were accounted for in the previous file)
        order = order[unrolled_micros[order] >= start_micros_1 - sample_time_us/2]
        # sort the unrolled micros and ADC readings, drop everything from file 2
        unrolled_micros = unrolled_micros[order]
        file_1_length = np.searchsorted(unrolled_micros, start_micros_2 - sample_time_us/2)  # file 1 now ends where file 2's clock starts, not at its original packet count
        time_orig_1 = np.array([file_info_1['dt']]).astype('datetime64[us]') + (unrolled_micros[0:file_1_length] - unrolled_micros[0]).astype('timedelta64[us]')
        time_orig_2 = np.array([file_info_2['dt']]).astype('datetime64[us]') + (unrolled_micros[file_1_length:] - unrolled_micros[file_1_length]).astype('timedelta64[us]')
        adc_reading = np.concatenate((adc_reading_1, adc_reading_2))[order]
        adc_reading_1 = adc_reading[:file_1_length]
        time_orig = np.concatenate((time_orig_1, time_orig_2))
        ds = xr.Dataset(pd.DataFrame(
                {'ADC':adc_reading,
                'pps_micro':unrolled_micros,
                'time_uncorrected':time_orig})).reset_index('dim_0').drop_vars('dim_0').rename_dims({'dim_0':'sample'})
        ds = interpolate_across_system_times(add_other_time_vars(ds), SAMPLE_RATE=SAMPLE_RATE)
        ds = ds.drop_vars(['dt_system', 'dt_adc', 'pps_micro', 'time_uncorrected'])
        ds = ds.sortby('time')
        ds['time'].attrs['time_source'] = 'Interpolated from file timestamps and system clock'
        cpu_serial = hex(file_info_1['cpu_id'])
    ds = ds.assign_coords({'sensor_num' : np.array([sensor_num], dtype='i4')})
    match sensor_relay:
        case 'a':
            sensor_relay = 0
        case 'b':
            sensor_relay = 1
        case 'c':
            sensor_relay = 2
        case _:
            raise ValueError(f'Unknown relay: {sensor_relay}')    
    ds = ds.assign(
        lat = ('sensor_num', np.array([sensor_lat], dtype='float32')),
        lon = ('sensor_num', np.array([sensor_lon], dtype='float32')),
        alt = ('sensor_num', np.array([sensor_alt], dtype='float32')),
        raspi_cpu_serial = ('sensor_num', np.array([cpu_serial],dtype=f'S{len(cpu_serial)}')),
        relay = ('sensor_num', np.array([sensor_relay], dtype='i4')),
        gps_err = ('sensor_num', np.array([file_info_1['gps_err']], dtype='float32')),
        geo_cal_scale = ('sensor_num', np.array([file_info_1['geo_cal_scale']], dtype='float32')),
        mass_cal_offset = ('sensor_num', np.array([file_info_1['mass_cal_offset']], dtype='float32')),
        resistor_ohms = ('sensor_num', np.array([file_info_1['resistor_ohms']], dtype='float32')),
        capacitor_farads = ('sensor_num', np.array([file_info_1['capacitor_farads']], dtype='float32')),
        RC_constant = ('sensor_num', np.array([file_info_1['RC_constant']], dtype='float32')),
        gain = ('sensor_num', np.array([file_info_1['gain']], dtype='float32')),
        static_cal_offset = ('sensor_num', np.array([file_info_1['static_cal_offset']], dtype='float32')),
        static_cal_scale = ('sensor_num', np.array([file_info_1['static_cal_scale']], dtype='float32'))
    )
    adc_var_long_name = 'Slow antenna ADC reading, raw'
    if ~np.isnan(file_info_1['mass_cal_offset']):
        adc_var_long_name = adc_var_long_name.replace('raw', 'noise floor adjusted to 0 by mass calibration')
        voltage_scaling = (5 / ((2**24) - 1))
        ds['ADC'] = (ds['ADC'].astype('float64') + file_info_1['mass_cal_offset']) * voltage_scaling
        voltage_offset = file_info_1['mass_cal_offset'] * voltage_scaling
        ds['ADC'].encoding['add_offset'] = voltage_offset
        ds['ADC'].encoding['scale_factor'] = voltage_scaling
        ds['ADC'].encoding['dtype'] = 'int32'
        ds['ADC'].encoding['_FillValue'] = -(2**31)
        ds['ADC'].attrs['units'] = 'volts'
        ds.attrs['Plate Radius (m)'] = 0.127
        ds.attrs['E-Field conversion instructions'] = 'To convert to E-Field in V/m, use the equation (A*V + B)/K, where A = static_cal_scale, V = ADC voltage, B = static_cal_offset, and K = (pi * plate_radius^2 * epsilon_0 * geo_cal_scale), where epsilon_0 = 8.854187817e-12 F/m.'
        ds.attrs['E-Field conversion equation'] = r'\frac{A V + B}{\pi r^2 \epsilon_0 \gamma}'
    else:
        ds['ADC'].attrs['units'] = 'bits'
    ds['ADC'].attrs['long_name'] = adc_var_long_name
    ds['time'].attrs['long_name'] = 'Time of the ADC sample in UTC'
    ds['lat'].attrs['long_name'] = 'Latitude of the sensor'
    ds['lon'].attrs['long_name'] = 'Longitude of the sensor'
    ds['alt'].attrs['long_name'] = 'Altitude of the sensor'
    ds['raspi_cpu_serial'].attrs['long_name'] = 'Raspberry pi id number'
    ds['relay'].attrs['long_name'] = 'Active relay of the ADC, 0=a, 1=b, 2=c'
    ds['gps_err'].attrs['long_name'] = 'Time in seconds since last GPS fix'
    ds['geo_cal_scale'].attrs['long_name'] = 'Geometric calibration scale factor for this sensor'
    ds['mass_cal_offset'].attrs['long_name'] = 'Mass calibration offset for this sensor'
    ds['resistor_ohms'].attrs['long_name'] = 'Resistance in ohms of the RC circuit'
    ds['capacitor_farads'].attrs['long_name'] = 'Capacitance in farads of the RC circuit'
    ds['RC_constant'].attrs['long_name'] = 'Time constant in seconds of the RC circuit'
    ds['gain'].attrs['long_name'] = 'Gain of the channel in use relative to other channels'
    ds['sensor_num'].attrs['long_name'] = 'ADC board number'
    comp_ds = compress_all(ds.isel(sample=slice(0, len(adc_reading_1))))
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(fileoutpath)
    comp_ds.to_netcdf(fileoutpath, engine='netcdf4')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert slow antenna raw data files to netCDF format, applying available calibrations and metadata.')
    parser.add_argument('-i', '--input', nargs='+', help='Path or paths to slow antenna files to convert.')
    parser.add_argument('-o', '--output', help='Directory to save netCDF output files. If unspecified, will save in a "processed" subdirectory of the directory of the input files.')
    parser.add_argument('--output-tree', help='Override the \'output\' argument and specify a root directory for the output tree. The output files will be saved in subdirectories matching the pattern of the input files, but with the root directory replaced by this argument. This is useful for processing files in a different directory structure than the input files.')
    parser.add_argument('-m', '--hardware-metadata', default='./hardware.csv', help='Path to a CSV file containing hardware metadata history for the sensor network.')
    parser.add_argument('--sample-rate', type=int, default=9600, help='Sample rate of the ADC in samples/second. Default is 9600.')
    args = parser.parse_args()

        
    SAMPLE_RATE = args.sample_rate
    if args.input is not None:
        if len(args.input) == 1:
            if os.path.isdir(args.input[0]):
                files_input = glob(os.path.join(args.input[0], '**/*.raw'), recursive=True)
                files_input += glob(os.path.join(args.input[0], '**/*.raw.gz'), recursive=True)
                files_input = sorted(files_input)
            else:
                files_input = args.input
        else:
            files_input = args.input
    else:
        files_input = glob('./input/**/*.raw', recursive=True)
        files_input += glob('./input/**/*.raw.gz', recursive=True)
        files_input = sorted(files_input)
    files = []
    filenames = []
    file_metadata_list = []
    file_sizes = []
    for f in files_input:
        if f.endswith('.gz') and os.path.getsize(f) >= 4:
            with open(f, 'rb') as fh:
                fh.seek(-4, os.SEEK_END) # the last 4 bytes of a gzip contain the uncompressed size
                file_size = int.from_bytes(fh.read(4), 'little')
        else:
            file_size = os.path.getsize(f)
        if file_size == 0:
            print(f"Warning: File {f} is empty and will be skipped.")
            continue
        files.append(f)
        fn = os.path.basename(f)
        filenames.append(fn)
        file_metadata_list.append(sa_common.parse_filename(fn))
        file_sizes.append(file_size)
    hardware_df = pd.read_csv(args.hardware_metadata, parse_dates=['start_dt', 'end_dt'])
    for i, fm in enumerate(file_metadata_list):
        fm['filename'] = filenames[i]
        fm['path'] = files[i]
        fm['size_bytes'] = file_sizes[i]
        fm['cpu_id_hex'] = hex(fm['cpu_id'])
        hw_metadata = hardware_df[(hardware_df['cpu_serial'] == fm['cpu_id_hex']) & (hardware_df['start_dt'] <= fm['dt']) & (hardware_df['end_dt'] >= fm['dt'])]
        if len(hw_metadata) != 1:
            print(f"Warning: Could not find unique hardware metadata for file {filenames[i]}. Found {len(hw_metadata)} matches. Calibration metadata will not be applied for this file.")
        else:
            fm['sensor_num'] = hw_metadata['sensor_num'].values[0]
            fm['geo_cal_scale'] = hw_metadata['geo_cal_scale'].values[0]
            fm['mass_cal_offset'] = hw_metadata['mass_cal_offset'].values[0]
            relay_in_use = fm['relay']
            fm['resistor_ohms'] = hw_metadata[f'channel_{relay_in_use}_resistor_ohms'].values[0]
            fm['capacitor_farads'] = hw_metadata[f'channel_{relay_in_use}_capacitor_farads'].values[0]
            fm['RC_constant'] = hw_metadata[f'channel_{relay_in_use}_RC_const_seconds'].values[0]
            fm['gain'] = hw_metadata[f'channel_{relay_in_use}_gain'].values[0]
            fm['static_cal_offset'] = hw_metadata[f'static_cal_offset_channel_{relay_in_use}'].values[0]
            fm['static_cal_scale'] = hw_metadata[f'static_cal_scale_channel_{relay_in_use}'].values[0]
    file_metadata_df = pd.DataFrame(file_metadata_list)
    # sort files by datetime extracted from filename
    file_metadata_df = file_metadata_df.sort_values('dt').reset_index(drop=True)
    # 9 bytes per sample, 9600 samples/second, so compute the expected time of the next file, with a 10% tolerance
    bytes_per_message = np.zeros(len(file_metadata_df), dtype='i8')
    bytes_per_message[file_metadata_df['filename_spec'] <= 3] = 9
    expected_file_interval = (file_metadata_df['size_bytes'] / (bytes_per_message * SAMPLE_RATE)) * 1.1
    file_metadata_df['expected_next_dt'] = file_metadata_df['dt'] + pd.to_timedelta(expected_file_interval, unit='s')

    # Group by sensor number
    all_sensors_metadata_df = [group.reset_index(drop=True) for _, group in file_metadata_df.groupby('cpu_id_hex')]
    if args.output_tree is not None:
        input_root = os.path.commonpath(file_metadata_df['path'].tolist())
    task_args = []
    for this_sensor_metadata_df in all_sensors_metadata_df:
        # Group by sensor deployment, continouous periods of time where each 'next file' is recorded immediately after the previous (with some tolerance)
        deployment_idx = this_sensor_metadata_df['expected_next_dt'].shift(1) < this_sensor_metadata_df['dt']
        this_sensor_metadata_df['deployment_idx'] = deployment_idx.cumsum()
        all_deployments_metadata_df = [group.reset_index(drop=True) for _, group in this_sensor_metadata_df.groupby('deployment_idx')]
        # Process each deployment in parallel, with dask. Each deployment is a set of files that are continouous in time, so we can use the end of one file to correct the next.
        for this_deployment_metadata_df in all_deployments_metadata_df:
            # convert dataframe to a list of dicts, which is smaller to transmit across memory pools 
            this_deployment_files = this_deployment_metadata_df.to_dict('records')
            if args.output_tree is not None:
                # Replace the root of the input path with the output tree root
                output_dir = os.path.join(args.output_tree, os.path.relpath(os.path.dirname(this_deployment_files[0]['path']), input_root))
            else:
                if args.output is None:
                    output_dir = os.path.join(os.path.dirname(this_deployment_files[0]['path']), 'processed')
                else:
                    output_dir = args.output
            # For the first file in the deployment, there is no previous file to use for correction, so set previous_filepath to None.
            if len(this_deployment_files) > 1:
                task_args.append((this_deployment_files[0], this_deployment_files[1], output_dir, None))
            else:
                print(f'Could not process file {this_deployment_files[0]["filename"]} because there is no previous file in the deployment to use for correction. Skipping this file.')
                continue
            # For subsequent files, use the previous file in the deployment.
            for i in range(2, len(this_deployment_files)):
                if args.output_tree is not None:
                    # Replace the root of the input path with the output tree root
                    output_dir = os.path.join(args.output_tree, os.path.relpath(os.path.dirname(this_deployment_files[i]['path']), input_root))
                else:
                    if args.output is None:
                        output_dir = os.path.join(os.path.dirname(this_deployment_files[i]['path']), 'processed')
                    else:
                        output_dir = args.output
                task_args.append((this_deployment_files[i-1], this_deployment_files[i], output_dir, this_deployment_files[i-2]['path']))
    n_cpus_to_use = os.cpu_count()
    cluster = LocalCluster(n_workers=n_cpus_to_use, threads_per_worker=1)
    client = cluster.get_client()
    # Submit every file pair in a single call. The scheduler runs in this process, so a long loop of client.submit
    # calls competes with it for the GIL and the workers sit mostly idle until the loop finishes.
    futures = client.map(process_file_pair, *zip(*task_args), pure=False) if task_args else []
    all_res = [(file_info_1['path'], future) for (file_info_1, _, _, _), future in zip(task_args, futures)]
    for n_done, _ in enumerate(as_completed(futures), 1):
        pct = n_done / len(futures)
        print(f'\r[{"#" * int(40 * pct):<40}] {n_done}/{len(futures)} file pairs ({pct:.0%})', end='', flush=True)
    print()
    wait(futures)
    failures = []
    for source_path, future in all_res:
        if future.status == 'error':
            failures.append((source_path, future.exception(), future.traceback()))
    client.close()
    cluster.close()

    n_ok = len(all_res) - len(failures)
    print(f'\nProcessed {n_ok} of {len(all_res)} file pairs successfully.')
    if failures:
        print(f'{len(failures)} file pairs failed:', file=sys.stderr)
        for source_path, exception, tb in failures:
            print(f'\n--- {source_path} ---', file=sys.stderr)
            traceback.print_exception(type(exception), exception, tb, file=sys.stderr)
        sys.exit(1)