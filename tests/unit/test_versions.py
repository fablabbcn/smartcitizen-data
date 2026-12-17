''' Processing per hardware version: each period with the channels (sensors) of its version '''
from datetime import datetime, timezone

import pandas as pd
import pytest

from fake_handler import FakeHandler

ADC = [{'id': 136, 'name': 'ADC_48_3', 'description': 'ADC', 'unit': 'V'},
       {'id': 139, 'name': 'ADC_49_1', 'description': 'ADC', 'unit': 'V'}]
BLUEPRINT = {'channels': [{'name': 'NO2_WE', 'function': 'channel_names', 'kwargs': {'channel': None}}]}


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def version(start, end, adc):
    return {'from_date': start, 'to_date': end,
            'channels': [{'name': 'NO2_WE', 'function': 'channel_names', 'kwargs': {'channel': adc}}]}


@pytest.fixture
def readings():
    index = pd.date_range('2024-11-30 23:00', '2025-01-01 02:00', freq='1h', tz='UTC')
    return pd.DataFrame({'ADC_48_3': 1.0, 'ADC_49_1': 2.0}, index=index)


def processed(device, readings, versions):
    device.versions = versions
    device.data = readings.copy()
    device.loaded = True
    return device.process()


def device_with_versions(make_device, versions):
    ''' Device channels are those of the latest version, as SCDevice gives them '''
    device = make_device({'channels': versions[-1]['channels']}, ADC)
    return device


def test_each_version_processes_its_period(make_device, readings):
    versions = [version(utc(2024, 4, 1), utc(2025, 1, 1), 'ADC_48_3'), version(utc(2025, 1, 1), None, 'ADC_49_1')]
    device = device_with_versions(make_device, versions)

    assert processed(device, readings, versions)

    no2_we = device.data['NO2_WE']
    assert (no2_we[:'2024-12-31 23:00'] == 1.0).all()
    assert (no2_we['2025-01-01 00:00':] == 2.0).all()
    # Current channels stay those of the device
    assert device.channels[0].kwargs['channel'] == 'ADC_49_1'


def test_added_and_changed_channels_apply_to_all_periods(make_device, readings):
    versions = [version(utc(2024, 4, 1), utc(2025, 1, 1), 'ADC_48_3'), version(utc(2025, 1, 1), None, 'ADC_49_1')]
    device = device_with_versions(make_device, versions)
    device.add_channel({'name': 'ADC_SUM', 'function': 'poly_ts',
                        'kwargs': {'channels': ['ADC_48_3', 'ADC_49_1']}})

    assert processed(device, readings, versions)
    assert (device.data['ADC_SUM'] == 3.0).all()

    # Changed in code: same definition for all periods
    device.channels[0].kwargs = {'channel': 'ADC_48_3'}
    assert processed(device, readings, versions)
    assert (device.data['NO2_WE'] == 1.0).all()


def test_version_with_circular_dependencies_fails(make_device, readings):
    versions = [version(utc(2024, 4, 1), utc(2025, 1, 1), 'ADC_48_3'), version(utc(2025, 1, 1), None, 'ADC_49_1')]
    versions[0]['channels'][0]['depends_on'] = ['NO2_WE']
    device = device_with_versions(make_device, versions)

    assert not processed(device, readings, versions)

    no2_we = device.data['NO2_WE']
    assert no2_we[:'2024-12-31 23:00'].isna().all()
    assert (no2_we['2025-01-01':] == 2.0).all()
    assert len(device.data) == len(readings)
    assert device.channels[0].depends_on == []


def test_data_before_the_first_version_is_not_processed(make_device, readings):
    # The sensors were not there yet (e.g. a new kit sending readings before its boards are fitted)
    versions = [version(utc(2024, 12, 15), None, 'ADC_48_3')]
    device = device_with_versions(make_device, versions)

    assert processed(device, readings, versions)

    no2_we = device.data['NO2_WE']
    assert no2_we[:'2024-12-14 23:00'].isna().all()
    assert (no2_we['2024-12-15':] == 1.0).all()
    assert len(device.data) == len(readings)


@pytest.mark.parametrize('min_date, loaded_from', [
    (None, utc(2024, 12, 15)),
    ('2024-10-01T00:00:00Z', utc(2024, 12, 15)),
    ('2024-12-20T10:00:00Z', utc(2024, 12, 20, 10)),
])
def test_loads_from_the_first_version(make_device, min_date, loaded_from):
    import asyncio
    versions = [version(utc(2024, 12, 15), utc(2025, 1, 1), 'ADC_48_3'), version(utc(2025, 1, 1), None, 'ADC_49_1')]
    device = device_with_versions(make_device, versions)
    device.versions = versions
    device.options.min_date = min_date

    asyncio.run(device.load())

    assert pd.Timestamp(device.handler.requested_min_date) == pd.Timestamp(loaded_from)


@pytest.mark.parametrize('versions', [[], [version(None, None, 'ADC_48_3')]])
def test_loads_from_min_date_without_a_first_version_date(make_device, versions):
    import asyncio
    device = make_device(BLUEPRINT, ADC)
    device.versions = versions
    device.options.min_date = None

    asyncio.run(device.load())

    assert device.handler.requested_min_date is None


def test_gap_between_versions_is_not_processed(make_device, readings):
    versions = [version(utc(2024, 4, 1), utc(2024, 12, 1), 'ADC_48_3'), version(utc(2025, 1, 1), None, 'ADC_49_1')]
    device = device_with_versions(make_device, versions)

    assert processed(device, readings, versions)

    no2_we = device.data['NO2_WE']
    assert no2_we['2024-12-01':'2024-12-31 23:00'].isna().all()
    assert (no2_we[:'2024-11-30 23:00'] == 1.0).all()
    assert (no2_we['2025-01-01':] == 2.0).all()
    assert len(device.data) == len(readings)


def test_without_versions(make_device, readings):
    blueprint = {'channels': [{'name': 'NO2_WE', 'function': 'channel_names', 'kwargs': {'channel': 'ADC_49_1'}}]}
    device = make_device(blueprint, ADC)

    assert processed(device, readings, [])

    assert (device.data['NO2_WE'] == 2.0).all()


def test_required_sensors_of_all_versions(make_device):
    device = make_device(BLUEPRINT, ADC)
    device.versions = [version(utc(2024, 4, 1), utc(2025, 1, 1), 'ADC_48_3'), version(utc(2025, 1, 1), None, 'ADC_49_1')]

    assert device.required_sensors == ['ADC_48_3', 'ADC_49_1']


def test_versions_come_from_the_handler(make_device, monkeypatch):
    versions = [version(utc(2025, 1, 1), None, 'ADC_49_1')]
    monkeypatch.setattr(FakeHandler, 'blueprint_name', 'sc_air')
    monkeypatch.setattr(FakeHandler, 'properties', {'channels': versions[0]['channels']})
    monkeypatch.setattr(FakeHandler, 'channels_by_version', versions)

    device = make_device(BLUEPRINT, ADC)

    assert device.blueprint == 'sc_air'
    assert device.versions == versions


def test_sensor_added_in_a_later_version(make_device, readings):
    # The second sensor only has readings from 2025: its channel is skipped before
    readings.loc[:'2024-12-31 23:00', 'ADC_49_1'] = float('nan')
    versions = [version(utc(2024, 4, 1), utc(2025, 1, 1), None), version(utc(2025, 1, 1), None, 'ADC_49_1')]
    device = device_with_versions(make_device, versions)
    device.channels.append(device.channels[0].model_copy(update={
        'name': 'SUM', 'function': 'poly_ts', 'kwargs': {'channels': ['ADC_49_1']}}))

    assert processed(device, readings, versions)

    assert device.data['SUM'][:'2024-12-31 23:00'].isna().all()
    assert (device.data['SUM']['2025-01-01':] == 2.0).all()


def test_processed_channels_are_posted(make_device, readings):
    import asyncio
    versions = [version(utc(2024, 4, 1), utc(2025, 1, 1), 'ADC_48_3'), version(utc(2025, 1, 1), None, 'ADC_49_1')]
    device = device_with_versions(make_device, versions)
    device.versions = versions
    # As load: device and handler share the data
    device.handler.data = readings.copy()
    device.data = device.handler.data
    device.loaded = True

    assert device.process()
    assert asyncio.run(device.post(columns='channels', dry_run=True))

    # The handler posts the processed channels, not only the readings it loaded
    assert 'NO2_WE' in device.handler.posted


def test_a_channel_that_exists_is_only_added_with_overwrite(make_device, readings):
    versions = [version(utc(2024, 4, 1), None, 'ADC_48_3')]
    device = device_with_versions(make_device, versions)
    total = {'name': 'ADC_SUM', 'function': 'poly_ts', 'kwargs': {'channels': ['ADC_48_3', 'ADC_49_1']}}
    assert device.add_channel(total)
    # Calculated from it, with the path to the function as LazyCallable takes it
    assert device.add_channel({'name': 'ADC_SUM_2', 'module': 'scdata.device', 'function': 'process.poly_ts',
                               'depends_on': ['ADC_SUM'], 'kwargs': {'channels': ['ADC_SUM'], 'coefficients': [2]}})

    # A notebook cell run again
    assert not device.add_channel(total)
    assert [channel.name for channel in device.channels] == ['NO2_WE', 'ADC_SUM', 'ADC_SUM_2']
    assert processed(device, readings, versions)
    assert (device.data['ADC_SUM_2'] == 6.0).all()

    # A function that does not exist does not replace it
    assert not device.add_channel(dict(total, function='poly_tss'), overwrite=True)
    assert device.channels[1].function == 'poly_ts'

    # Two definitions with that name: both are replaced
    device.channels.insert(2, device.channels[1].model_copy())
    difference = dict(total, kwargs={'channels': ['ADC_48_3', 'ADC_49_1'], 'coefficients': [1, -1]})
    assert device.add_channel(difference, overwrite=True)
    assert [channel.name for channel in device.channels] == ['NO2_WE', 'ADC_SUM', 'ADC_SUM_2']
    # The values of the previous definition, and those calculated from them, are dropped
    assert not {'ADC_SUM', 'ADC_SUM_2'} & set(device.data.columns)
    assert processed(device, readings, versions)
    assert (device.data['ADC_SUM'] == -1.0).all() and (device.data['ADC_SUM_2'] == -2.0).all()


def test_an_overwritten_channel_drops_what_older_versions_calculated_from_it(make_device, readings):
    old = version(utc(2024, 4, 1), utc(2025, 1, 1), 'ADC_48_3')
    old['channels'].append({'name': 'DOUBLE', 'function': 'poly_ts', 'depends_on': ['NO2_WE'],
                            'kwargs': {'channels': ['NO2_WE'], 'coefficients': [2]}})
    versions = [old, version(utc(2025, 1, 1), None, 'ADC_49_1')]
    device = device_with_versions(make_device, versions)
    device.versions = versions
    device.data = readings.assign(NO2_WE=1.0, DOUBLE=2.0)

    assert device.add_channel({'name': 'NO2_WE', 'function': 'channel_names', 'kwargs': {'channel': 'ADC_49_1'}},
                              overwrite=True)
    assert not {'NO2_WE', 'DOUBLE'} & set(device.data.columns)

def test_a_module_that_fails_to_import_is_an_error_of_its_channel(make_device, readings, tmp_path, monkeypatch):
    (tmp_path / 'broken_channels.py').write_text("raise RuntimeError('broken')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    versions = [version(utc(2024, 4, 1), None, 'ADC_48_3')]
    device = device_with_versions(make_device, versions)

    assert not device.add_channel({'name': 'BROKEN', 'module': 'broken_channels', 'function': 'f'})
    device.channels.append(device.channels[0].model_copy(update={'name': 'BROKEN', 'module': 'broken_channels',
                                                                 'function': 'f'}))
    # The other channels are processed, on all the data
    assert not processed(device, readings, versions)
    assert (device.data['NO2_WE'] == 1.0).all() and len(device.data) == len(readings)


def test_channels_that_cannot_be_sorted_are_kept(make_device, readings):
    versions = [version(utc(2024, 4, 1), None, 'ADC_48_3')]
    device = device_with_versions(make_device, versions)
    device.add_channel({'name': 'NO2_DOUBLE', 'function': 'poly_ts', 'depends_on': ['NO2_WE'],
                        'kwargs': {'channels': ['NO2_WE'], 'coefficients': [2]}})
    assert processed(device, readings, versions)
    # A channel with dependencies, twice
    device.channels.append(device.channels[-1].model_copy())

    assert not processed(device, readings, versions)
    assert not device.processed
    # Not None: they can be fixed and processed again
    assert [channel.name for channel in device.channels] == ['NO2_WE', 'NO2_DOUBLE', 'NO2_DOUBLE']
    device.channels.pop()
    assert processed(device, readings, versions)
    assert (device.data['NO2_DOUBLE'] == 2.0).all()


def test_an_overwritten_channel_drops_its_multi_column_outputs(make_device, readings, tmp_path, monkeypatch):
    (tmp_path / 'pair_channels.py').write_text(
        "from pandas import DataFrame\n"
        "from scdata.device.process.error_codes import ProcessResult, StatusCode\n"
        "def pair(dataframe, columns, scale):\n"
        "    data = DataFrame({column: scale * dataframe['ADC_48_3'] for column in columns})\n"
        "    return ProcessResult(data, StatusCode.SUCCESS)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    versions = [version(utc(2024, 4, 1), None, 'ADC_48_3')]
    device = device_with_versions(make_device, versions)
    pair = {'name': 'PAIR', 'module': 'pair_channels', 'function': 'pair',
            'kwargs': {'columns': ['LOW', 'HIGH'], 'scale': 1}}
    assert device.add_channel(pair)
    assert processed(device, readings, versions)
    assert {'PAIR_LOW', 'PAIR_HIGH'} <= set(device.data.columns)

    # The new definition writes other columns: those of the old one are dropped,
    # and a raw column that only shares the prefix is kept
    device.data['PAIR_RAW'] = 7.0
    assert device.add_channel(dict(pair, kwargs={'columns': ['LOW'], 'scale': 3}), overwrite=True)
    assert not {'PAIR_LOW', 'PAIR_HIGH'} & set(device.data.columns)
    assert (device.data['PAIR_RAW'] == 7.0).all()


def test_a_column_loaded_from_the_source_is_not_an_output_of_an_earlier_process(
        make_device, readings, tmp_path, monkeypatch):
    import asyncio
    (tmp_path / 'pair_channels.py').write_text(
        "from pandas import DataFrame\n"
        "from scdata.device.process.error_codes import ProcessResult, StatusCode\n"
        "def pair(dataframe, columns, scale):\n"
        "    data = DataFrame({column: scale * dataframe['ADC_48_3'] for column in columns})\n"
        "    return ProcessResult(data, StatusCode.SUCCESS)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    versions = [version(utc(2024, 4, 1), None, 'ADC_48_3')]
    device = device_with_versions(make_device, versions)
    pair = {'name': 'PAIR', 'module': 'pair_channels', 'function': 'pair',
            'kwargs': {'columns': ['LOW', 'HIGH'], 'scale': 1}}
    assert device.add_channel(pair)
    assert processed(device, readings, versions)

    # The source now has a raw column named as one of PAIR's outputs, and the device loads again
    monkeypatch.setattr(FakeHandler, 'readings', readings.assign(PAIR_LOW=7.0))
    device.options.channels = []
    asyncio.run(device.load())
    assert (device.data['PAIR_LOW'] == 7.0).all()

    assert device.add_channel(dict(pair, kwargs={'columns': ['LOW'], 'scale': 3}), overwrite=True)
    assert (device.data['PAIR_LOW'] == 7.0).all()
