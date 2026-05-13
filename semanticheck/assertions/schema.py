"""assert_schema: Validate that an LLM response conforms to a JSON schema or Pydantic model."""

from __future__ import annotations

import json
from typing import Any


def assert_schema(response: str, schema: Any) -> Any:
    """
    Assert that `response` (JSON string) conforms to `schema`.

    Parameters
    ----------
    response : str
        The LLM output to evaluate. Must be valid JSON.
    schema : dict | type
        A JSON Schema dict or a Pydantic BaseModel class.

    Returns
    -------
    Any
        Parsed and validated object.

    Examples
    --------
    >>> assert_schema(response, {"type": "object", "required": ["name"]})
    >>> assert_schema(response, MyPydanticModel)
    """
    try:
        data = json.loads(response)
    except json.JSONDecodeError as e:
        raise AssertionError(
            f"Schema assertion failed — response is not valid JSON.\n"
            f"  Error: {e}\n"
            f"  Response preview: {response[:200]!r}"
        )

    if _is_pydantic(schema):
        try:
            return schema.model_validate(data)
        except Exception as e:
            raise AssertionError(f"Pydantic validation error.\n  Error: {e}")

    if isinstance(schema, dict):
        try:
            import jsonschema
            jsonschema.validate(data, schema)
        except ImportError:
            _validate_simple(data, schema)
        except Exception as e:
            ValidationError = None
            try:
                from jsonschema.exceptions import ValidationError as _ValidationError

                ValidationError = _ValidationError
            except Exception:
                ValidationError = None

            if ValidationError is not None and isinstance(e, ValidationError) and e.validator == "required":
                missing_key = None
                if isinstance(e.validator_value, list) and e.validator_value:
                    missing_key = e.validator_value[0]
                if missing_key:
                    raise AssertionError(f"Missing required field: {missing_key!r}")
            raise AssertionError(f"JSON Schema validation error.\n  Error: {e}")
        return data

    raise TypeError(f"schema must be a dict or Pydantic model, got {type(schema)}")


def _is_pydantic(obj: Any) -> bool:
    try:
        from pydantic import BaseModel
        return isinstance(obj, type) and issubclass(obj, BaseModel)
    except ImportError:
        return False


def _validate_simple(data: Any, schema: dict) -> None:
    type_map: dict[str, type[Any] | tuple[type[Any], ...]] = {
        "object": dict,
        "array": list,
        "string": str,
        "number": (int, float),
        "integer": int,
        "boolean": bool,
        "null": type(None),
    }
    if t := schema.get("type"):
        expected = type_map.get(t)
        if expected is not None and not isinstance(data, expected):
            raise AssertionError(f"Expected type {t!r}, got {type(data).__name__!r}")
    if isinstance(data, dict):
        for key in schema.get("required", []):
            if key not in data:
                raise AssertionError(f"Missing required field: {key!r}")
