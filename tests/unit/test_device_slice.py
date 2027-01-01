import asyncio

import pandas as pd
import pytest

from conftest import ADC_48_3


def test_slice_loaded_readings(make_device):
    index = pd.date_range('2025-10-18', periods=10, freq='12h', tz='UTC')
    readings = pd.DataFrame({'ADC_48_3': 0.2}, index=index)
    blueprint = {'channels': [{'name': 'NO2_WE', 'function': 'channel_names', 'kwargs': {'channel': 'ADC_48_3'}}]}
    device = make_device(blueprint, [ADC_48_3], readings)
    assert asyncio.run(device.load())

    period = device['2025-10-19':'2025-10-21']
    pd.testing.assert_frame_equal(period.data, readings.iloc[2:8])
    assert period.id == device.id
    pd.testing.assert_frame_equal(period.handler.data, period.data)
    assert period.process()
    assert 'NO2_WE' in period.data

    period.data.iloc[0, 0] = 1.0
    period.channels.clear()
    pd.testing.assert_frame_equal(device.data, readings)
    pd.testing.assert_frame_equal(device.handler.data, readings)
    assert device.channels


def test_slice_checks_use_only_the_selected_rows(make_device, index):
    device = make_device({'checks': [{'name': 'GAPS', 'function': 'find_gaps'}]}, [ADC_48_3])
    device.data = pd.DataFrame({'ADC_48_3': 0.2}, index=index)
    device.loaded = True
    assert device.health_checks()

    period = device[index[4]:]
    pd.testing.assert_frame_equal(period.qc_data, device.qc_data.iloc[4:])
    assert not period.checked and not period.health and not period.quality_metrics
    assert period.health_checks()
    assert period.health['rows'] == 6
    assert device.health['rows'] == 10
    assert not device[:'2025'].loaded


def test_slice_needs_loaded_data_and_date_bounds(make_device):
    device = make_device({}, [ADC_48_3])
    with pytest.raises(ValueError, match='load'):
        device['2025':]
    with pytest.raises(TypeError):
        device['2025']
