import pytest
from pydantic import ValidationError

from script.function_calling import WeatherArgs


def test_valid_weather_args():
    """合法参数能通过校验，城市名两端的空格会被去掉。"""
    args = WeatherArgs.model_validate_json('{"city": " 杭州 ", "unit": "celsius"}')

    assert args.city == "杭州"
    assert args.unit == "celsius"


def test_missing_unit():
    """缺少必填字段 unit 时，校验应指出缺了哪个字段。"""
    with pytest.raises(ValidationError) as exc_info:
        WeatherArgs.model_validate_json('{"city": "杭州"}')

    error = exc_info.value.errors()[0]
    assert error["loc"] == ("unit",)
    assert error["type"] == "missing"


def test_invalid_unit():
    """unit 只能是 celsius 或 fahrenheit，不能是 kelvin。"""
    with pytest.raises(ValidationError) as exc_info:
        WeatherArgs.model_validate_json('{"city": "杭州", "unit": "kelvin"}')

    error = exc_info.value.errors()[0]
    assert error["loc"] == ("unit",)
    assert error["type"] == "literal_error"
