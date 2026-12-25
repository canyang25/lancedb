# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The LanceDB Authors

"""Pydantic adapter for LanceDB."""

from __future__ import annotations

import copy
import inspect
import sys
import types
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    List,
    Literal,
    Type,
    Union,
    _GenericAlias,
    GenericAlias,
    get_args,
    get_origin,
)

import pyarrow as pa
import pydantic
from pydantic_core import CoreSchema, core_schema

from .schema import _validate_nullable, _validate_vector_dimension

if TYPE_CHECKING:
    from pydantic.fields import FieldInfo

    from .embeddings import EmbeddingFunctionConfig


class FixedSizeListMixin(ABC):
    @staticmethod
    @abstractmethod
    def dim() -> int:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def value_arrow_type() -> pa.DataType:
        raise NotImplementedError


def vector(dim: int, value_type: pa.DataType = pa.float32()):
    # TODO: remove in future release
    from warnings import warn

    warn(
        "lancedb.pydantic.vector() is deprecated, use lancedb.pydantic.Vector instead."
        "This function will be removed in future release",
        DeprecationWarning,
    )
    return Vector(dim, value_type)


def _vector_item_schema(value_type: pa.DataType) -> CoreSchema:
    """The Pydantic schema for one element of a ``Vector``.

    Integer elements are bounded to the range the Arrow type can hold, so a
    value such as 256 in a ``uint8`` vector fails validation instead of
    failing later, when the row is converted to Arrow. Other Arrow types
    have no element schema that matches the stored type, so they are
    rejected here rather than silently validated as floats.
    """
    if isinstance(value_type, pa.DataType) and pa.types.is_integer(value_type):
        bit_width = value_type.bit_width
        if pa.types.is_signed_integer(value_type):
            return core_schema.int_schema(
                ge=-(2 ** (bit_width - 1)), le=2 ** (bit_width - 1) - 1
            )
        return core_schema.int_schema(ge=0, le=2**bit_width - 1)
    if isinstance(value_type, pa.DataType) and pa.types.is_floating(value_type):
        return core_schema.float_schema()
    raise TypeError(
        "value_type must be an integer or floating point Arrow type, "
        f"got {value_type!r}"
    )


def Vector(
    dim: int, value_type: pa.DataType = pa.float32(), nullable: bool = True
) -> Type[FixedSizeListMixin]:
    """Pydantic Vector Type.

    !!! warning
        Experimental feature.

    Parameters
    ----------
    dim : int
        The dimension of the vector.
    value_type : pyarrow.DataType, optional
        The value type of the vector, by default pa.float32()
    nullable : bool, optional
        Whether the vector is nullable, by default it is True.

    Raises
    ------
    TypeError
        If ``dim`` is a boolean or cannot be interpreted as an integer, if
        ``nullable`` is neither ``bool`` nor ``numpy.bool_``, or if
        ``value_type`` is not an integer or floating point Arrow type.
    ValueError
        If ``dim`` is not positive.
    OverflowError
        If ``dim`` does not fit in a 32-bit signed integer.

    Examples
    --------

    >>> import pydantic
    >>> from lancedb.pydantic import Vector
    ...
    >>> class MyModel(pydantic.BaseModel):
    ...     id: int
    ...     url: str
    ...     embeddings: Vector(768)
    >>> schema = pydantic_to_schema(MyModel)
    >>> assert schema == pa.schema([
    ...     pa.field("id", pa.int64(), False),
    ...     pa.field("url", pa.utf8(), False),
    ...     pa.field("embeddings", pa.list_(pa.float32(), 768))
    ... ])

    Notes
    -----
    ``Vector`` creates a type dynamically, so calls such as ``Vector(768)`` are
    not valid static type annotations. For an embedding field, use the standard
    ``list[float]`` annotation when running mypy; ``VectorField`` supplies the
    fixed dimension to LanceDB::

        class MyModel(LanceModel):
            text: str = embeddings.SourceField()
            vector: list[float] = embeddings.VectorField()

    """

    # TODO: make a public parameterized type.
    dim = _validate_vector_dimension(dim, "dim")
    nullable = _validate_nullable(nullable)
    item_schema = _vector_item_schema(value_type)

    class FixedSizeList(list, FixedSizeListMixin):
        def __repr__(self):
            return f"FixedSizeList(dim={dim})"

        @staticmethod
        def nullable() -> bool:
            return nullable

        @staticmethod
        def dim() -> int:
            return dim

        @staticmethod
        def value_arrow_type() -> pa.DataType:
            return value_type

        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source_type: Any, _handler: pydantic.GetCoreSchemaHandler
        ) -> CoreSchema:
            return core_schema.no_info_after_validator_function(
                cls,
                core_schema.list_schema(
                    min_length=dim,
                    max_length=dim,
                    items_schema=item_schema,
                ),
            )

    return FixedSizeList


def _raise_bare_vector_error(*_args):
    raise TypeError("Vector must be parameterized with a dimension, e.g. Vector(128).")


# Pydantic otherwise inspects the bare factory as a field type and produces
# misleading errors about its internal annotations.
setattr(Vector, "__get_pydantic_core_schema__", _raise_bare_vector_error)


def MultiVector(
    dim: int, value_type: pa.DataType = pa.float32(), nullable: bool = True
) -> Type:
    """Pydantic MultiVector Type for multi-vector embeddings.

    This type represents a list of vectors, each with the same dimension.
    Useful for models that produce multiple embeddings per input, like ColPali.

    Parameters
    ----------
    dim : int
        The dimension of each vector in the multi-vector.
    value_type : pyarrow.DataType, optional
        The value type of the vectors, by default pa.float32()
    nullable : bool, optional
        Whether the multi-vector is nullable, by default it is True.

    Raises
    ------
    TypeError
        If ``dim`` is a boolean or cannot be interpreted as an integer, if
        ``nullable`` is neither ``bool`` nor ``numpy.bool_``, or if
        ``value_type`` is not an integer or floating point Arrow type.
    ValueError
        If ``dim`` is not positive.
    OverflowError
        If ``dim`` does not fit in a 32-bit signed integer.

    Examples
    --------

    >>> import pydantic
    >>> from lancedb.pydantic import MultiVector
    ...
    >>> class MyModel(pydantic.BaseModel):
    ...     id: int
    ...     text: str
    ...     embeddings: MultiVector(128)  # List of 128-dimensional vectors
    >>> schema = pydantic_to_schema(MyModel)
    >>> assert schema == pa.schema([
    ...     pa.field("id", pa.int64(), False),
    ...     pa.field("text", pa.utf8(), False),
    ...     pa.field("embeddings", pa.list_(pa.list_(pa.float32(), 128)))
    ... ])

    """

    dim = _validate_vector_dimension(dim, "dim")
    nullable = _validate_nullable(nullable)
    item_schema = _vector_item_schema(value_type)

    class MultiVectorList(list, FixedSizeListMixin):
        def __repr__(self):
            return f"MultiVector(dim={dim})"

        @staticmethod
        def nullable() -> bool:
            return nullable

        @staticmethod
        def dim() -> int:
            return dim

        @staticmethod
        def value_arrow_type() -> pa.DataType:
            return value_type

        @staticmethod
        def is_multi_vector() -> bool:
            return True

        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source_type: Any, _handler: pydantic.GetCoreSchemaHandler
        ) -> CoreSchema:
            return core_schema.no_info_after_validator_function(
                cls,
                core_schema.list_schema(
                    items_schema=core_schema.list_schema(
                        min_length=dim,
                        max_length=dim,
                        items_schema=item_schema,
                    ),
                ),
            )

    return MultiVectorList


def _raise_bare_multivector_error(*_args):
    raise TypeError(
        "MultiVector must be parameterized with a dimension, e.g. MultiVector(128)."
    )


setattr(MultiVector, "__get_pydantic_core_schema__", _raise_bare_multivector_error)


def _py_type_to_arrow_type(py_type: Type[Any], field: FieldInfo) -> pa.DataType:
    """Convert a field with native Python type to Arrow data type.

    Raises
    ------
    TypeError
        If the type is not supported.
    """
    if py_type is int:
        return pa.int64()
    elif py_type is float:
        return pa.float64()
    elif py_type is str:
        return pa.utf8()
    elif py_type is bool:
        return pa.bool_()
    elif py_type is bytes:
        return pa.binary()
    elif py_type in (date, pydantic.PastDate, pydantic.FutureDate):
        return pa.date32()
    elif py_type in (datetime, pydantic.PastDatetime, pydantic.FutureDatetime):
        # PastDatetime/FutureDatetime only constrain the value and accept naive and
        # aware values alike, so they are stored like a plain datetime.
        tz = get_extras(field, "tz")
        return pa.timestamp("us", tz=tz)
    elif py_type is pydantic.NaiveDatetime:
        if get_extras(field, "tz") is not None:
            raise ValueError(
                "NaiveDatetime fields cannot specify a non-None 'tz' in "
                "json_schema_extra. Remove the 'tz' setting or use AwareDatetime."
            )
        return pa.timestamp("us")
    elif py_type is pydantic.AwareDatetime:
        tz = get_extras(field, "tz") or "UTC"
        return pa.timestamp("us", tz=tz)
    elif py_type is time:
        return pa.time64("us")
    elif py_type is timedelta:
        return pa.duration("us")
    elif py_type is Decimal:
        return _decimal_arrow_type(field)
    elif py_type is uuid.UUID:
        # pyarrow cannot convert a UUID nested in a list, struct, or map to the
        # Arrow uuid extension type, so the canonical string keeps those fields
        # writable. ``restore_stored_row`` turns the string back into a UUID
        # before model validation.
        return pa.utf8()
    elif get_origin(py_type) is Literal:
        # Store a Literal as the type of its values, e.g. Literal["a", "b"] as utf8.
        # A None value makes the field nullable and has no type of its own.
        value_types = {type(value) for value in _literal_values_without_none(py_type)}
        if len(value_types) != 1:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. All values of a Literal must have the same type."
            )
        return _pydantic_type_to_arrow_type(value_types.pop(), field)
    elif getattr(py_type, "__origin__", None) in (set, frozenset):
        # Stored as a list of its elements.
        args = getattr(py_type, "__args__", None)
        if not args:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. Specify the element type, e.g. set[int] instead "
                "of a bare set."
            )
        if _contains_model(args[0]):
            # model_dump() turns each model into a dict, which cannot go in a set.
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. Pydantic cannot dump a set of models, so it cannot "
                "be written. Use a List of the model instead."
            )
        return _pydantic_list_child_to_arrow(args[0], field)
    elif getattr(py_type, "__origin__", None) in (list, tuple, Sequence):
        # A bare, unparameterised ``typing.List`` / ``typing.Tuple`` matches this
        # branch (its ``__origin__`` is ``list`` / ``tuple``) but has no
        # ``__args__``, so we cannot infer the element type. Raise a clear
        # ``TypeError`` instead of crashing with an opaque ``AttributeError``.
        args = getattr(py_type, "__args__", None)
        if not args:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. Specify the element type, e.g. List[int] instead "
                "of a bare List."
            )
        # An Arrow list has a single element type, so a tuple such as
        # Tuple[int, str] cannot be stored as one. Tuple[int, ...] is homogeneous.
        element_types = {arg for arg in args if arg is not Ellipsis}
        if len(element_types) > 1:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. All tuple elements must have the same type; use a "
                "nested LanceModel for a fixed set of fields with different types."
            )
        child = args[0]
        return _pydantic_list_child_to_arrow(child, field)
    elif py_type is dict or get_origin(py_type) in (dict, Mapping):
        args = get_args(py_type)
        if len(args) != 2:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. Specify the key and value types, e.g. dict[str, int] "
                "instead of a bare dict."
            )
        key_type, value_type = args
        if _unwrap_optional_annotation(key_type) is not None:
            raise TypeError(
                "Converting Pydantic type to Arrow Type: unsupported type "
                f"{py_type}. Map keys cannot be null."
            )
        # Map values are always nullable in Arrow, so Optional values unwrap.
        unwrapped = _unwrap_optional_annotation(value_type)
        return pa.map_(
            _pydantic_type_to_arrow_type(key_type, field),
            _pydantic_type_to_arrow_type(
                value_type if unwrapped is None else unwrapped, field
            ),
        )
    raise TypeError(
        f"Converting Pydantic type to Arrow Type: unsupported type {py_type}."
    )


def _pydantic_model_to_fields(model: pydantic.BaseModel) -> List[pa.Field]:
    return [
        _pydantic_to_field(name, field)
        for name, field in model.model_fields.items()
        if field.exclude is not True
    ]


def _pydantic_type_to_arrow_type(tp: Any, field: FieldInfo) -> pa.DataType:
    def _safe_issubclass(candidate: Any, base: type) -> bool:
        try:
            return issubclass(candidate, base)
        except TypeError:
            return False

    tp = _resolve_named_type(tp)
    if get_origin(tp) is Annotated and _annotation_contains_decimal(tp):
        # Unwrap Annotated only for Decimal. A general unwrap would accept
        # nested annotations, such as a Literal of plain Enum members, whose
        # rows can be written and then fail model readback.
        args = get_args(tp)
        field = _field_with_metadata(field, args[1:])
        inner = args[0]
        unwrapped = _unwrap_optional_annotation(inner)
        return _pydantic_type_to_arrow_type(
            inner if unwrapped is None else unwrapped, field
        )
    if inspect.isclass(tp):
        if _safe_issubclass(tp, pydantic.RootModel):
            return _pydantic_to_arrow_type(tp.model_fields["root"])
        if _safe_issubclass(tp, pydantic.BaseModel):
            # Struct
            fields = _pydantic_model_to_fields(tp)
            return pa.struct(fields)
        if _safe_issubclass(tp, FixedSizeListMixin):
            if getattr(tp, "is_multi_vector", lambda: False)():
                return pa.list_(pa.list_(tp.value_arrow_type(), tp.dim()))
            # For regular Vector
            return pa.list_(tp.value_arrow_type(), tp.dim())
        if _safe_issubclass(tp, Enum):
            # Map Enum to the Arrow type of its value.
            # For string-valued enums, use dictionary encoding for efficiency.
            # For integer enums, use the native type.
            value_types = {type(m.value) for m in tp}
            if len(value_types) > 1:
                raise TypeError(
                    f"Converting Pydantic Enum {tp.__name__} to Arrow Type: "
                    "all enum values must have the same type."
                )
            if len(value_types) == 1:
                value_type = value_types.pop()
                if value_type is str:
                    # Use dictionary encoding for string enums
                    return pa.dictionary(pa.int32(), pa.utf8())
                return _py_type_to_arrow_type(value_type, field)
            return pa.utf8()
    return _py_type_to_arrow_type(tp, field)


def _is_recursive_alias(alias: Any) -> bool:
    """Whether a type alias refers to itself, as in ``type Tree = list[Tree]``."""
    pending = [alias.__value__]
    seen = []
    while pending:
        tp = pending.pop()
        if tp is alias:
            return True
        if hasattr(tp, "__value__") and not any(tp is other for other in seen):
            seen.append(tp)
            pending.append(tp.__value__)
        pending.extend(get_args(tp))
    return False


def _resolve_named_type(tp: Any) -> Any:
    """Return the type that a ``NewType`` or a type alias stands for.

    Both validate and store as their underlying type. A type alias is created by
    the ``type`` statement or ``TypeAliasType``. Recursive aliases, which have no
    Arrow equivalent, and parameterized generic aliases are returned unchanged.
    """
    while get_origin(tp) is None and not inspect.isclass(tp):
        if hasattr(tp, "__supertype__"):
            tp = tp.__supertype__
        elif hasattr(tp, "__value__") and not _is_recursive_alias(tp):
            tp = tp.__value__
        else:
            break
    return tp


def _pydantic_list_child_to_arrow(child: Any, field: FieldInfo) -> pa.DataType:
    unwrapped = _unwrap_optional_annotation(child)
    if unwrapped is not None:
        return pa.list_(
            pa.field("item", _pydantic_type_to_arrow_type(unwrapped, field), True)
        )
    resolved = _resolve_named_type(child)
    if inspect.isclass(resolved) and issubclass(resolved, FixedSizeListMixin):
        # A Vector/MultiVector child carries its own nullability, which the
        # bare pa.list_(type) form would drop (the item defaults to nullable).
        return pa.list_(
            pa.field(
                "item",
                _pydantic_type_to_arrow_type(child, field),
                resolved.nullable(),
            )
        )
    return pa.list_(_pydantic_type_to_arrow_type(child, field))


def _field_with_metadata(field: FieldInfo, extra: tuple[Any, ...]) -> FieldInfo:
    """Copy ``field`` and append metadata carried by a nested ``Annotated``.

    Pydantic stores ``Field(max_digits=..., decimal_places=...)`` as a
    ``FieldInfo`` inside ``Annotated``. The decimal constraints live on that
    object's metadata, not on the ``FieldInfo`` itself.
    """
    copied = copy.copy(field)
    flattened = []
    for item in extra:
        nested = getattr(item, "metadata", None)
        if nested is not None and not hasattr(item, "max_digits"):
            flattened.extend(nested)
        else:
            flattened.append(item)
    copied.metadata = [*field.metadata, *flattened]
    return copied


def _annotation_contains_decimal(tp: Any) -> bool:
    """Whether ``tp`` is ``Decimal``, including Optional and Annotated wrappers."""
    tp = _resolve_named_type(tp)
    if tp is Decimal:
        return True
    if get_origin(tp) is Annotated:
        return _annotation_contains_decimal(get_args(tp)[0])
    unwrapped = _unwrap_optional_annotation(tp)
    if unwrapped is not None:
        return _annotation_contains_decimal(unwrapped)
    return False


def _decimal_arrow_type(field: FieldInfo) -> pa.DataType:
    """Map a Decimal field to ``decimal128`` or ``decimal256``.

    Arrow decimals need a precision and a scale. Pydantic stores those as
    ``max_digits`` and ``decimal_places`` on the field or on a nested
    ``Annotated`` wrapper.
    """
    max_digits = None
    decimal_places = None
    for item in field.metadata:
        digits = getattr(item, "max_digits", None)
        places = getattr(item, "decimal_places", None)
        if digits is not None:
            max_digits = digits
        if places is not None:
            decimal_places = places
    if max_digits is None or decimal_places is None:
        raise TypeError(
            "Converting Pydantic type to Arrow Type: Decimal fields need both "
            "max_digits and decimal_places, for example "
            "Annotated[Decimal, Field(max_digits=10, decimal_places=2)]. "
            "On Pydantic before 2.8, write an optional Decimal as "
            "Optional[Annotated[Decimal, Field(max_digits=..., decimal_places=...)]]."
        )
    if not isinstance(max_digits, int) or not isinstance(decimal_places, int):
        raise TypeError(
            "Converting Pydantic type to Arrow Type: Decimal max_digits and "
            "decimal_places must be integers."
        )
    if max_digits < 1 or decimal_places < 0 or decimal_places > max_digits:
        raise TypeError(
            "Converting Pydantic type to Arrow Type: Decimal max_digits must be "
            "at least 1, and decimal_places must be between 0 and max_digits."
        )
    if max_digits > 76:
        raise TypeError(
            "Converting Pydantic type to Arrow Type: Decimal fields support at "
            "most 76 digits."
        )
    if max_digits <= 38:
        return pa.decimal128(max_digits, decimal_places)
    return pa.decimal256(max_digits, decimal_places)


def _contains_model(tp: Any) -> bool:
    """Whether a Pydantic model appears anywhere in a type annotation."""
    tp = _resolve_named_type(tp)
    if get_origin(tp) is None and inspect.isclass(tp):
        if issubclass(tp, pydantic.BaseModel):
            return True
    return any(_contains_model(arg) for arg in get_args(tp))


def _literal_values_without_none(literal: Any) -> tuple:
    """Return the values of a Literal, dropping None, which makes it nullable.

    A plain Enum member is stored as its value and does not equal it, so a
    nullable Literal of one could not be read back. Its None is kept, and the
    Literal is rejected for mixing value types, as it was before None counted
    as nullability.
    """
    values = get_args(literal)
    non_none = tuple(value for value in values if value is not None)
    if any(isinstance(v, Enum) and not isinstance(v, type(v.value)) for v in non_none):
        return values
    return non_none


def _unwrap_optional_annotation(annotation: Any) -> Any | None:
    """Return the non-null type of an optional annotation, or None if not optional."""
    unwrapped = _unwrap_optional_layer(_resolve_named_type(annotation))
    if unwrapped is None:
        return None
    # Python flattens Optional[Optional[str]], but not an Optional of a type alias
    # that is optional itself.
    inner = _unwrap_optional_annotation(unwrapped)
    return unwrapped if inner is None else inner


def _unwrap_optional_layer(annotation: Any) -> Any | None:
    if get_origin(annotation) is Literal:
        # Literal["a", None] is the same type as Optional[Literal["a"]] (PEP 586).
        values = get_args(annotation)
        non_none = _literal_values_without_none(annotation)
        if non_none and len(non_none) != len(values):
            return Literal[non_none]
        return None
    if isinstance(annotation, (_GenericAlias, GenericAlias)):
        origin = annotation.__origin__
        args = annotation.__args__
        if origin == Union:
            non_none = [arg for arg in args if arg is not type(None)]
            if len(non_none) == 1 and len(non_none) != len(args):
                return non_none[0]
    elif sys.version_info >= (3, 10) and isinstance(annotation, types.UnionType):
        args = annotation.__args__
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1 and len(non_none) != len(args):
            return non_none[0]
    return None


def _pydantic_to_arrow_type(field: FieldInfo) -> pa.DataType:
    """Convert a Pydantic FieldInfo to Arrow DataType"""
    embedding_vector_type = _embedding_vector_to_arrow_type(field)
    if embedding_vector_type is not None:
        return embedding_vector_type

    unwrapped = _unwrap_optional_annotation(field.annotation)
    if unwrapped is not None:
        return _pydantic_type_to_arrow_type(unwrapped, field)
    if isinstance(field.annotation, (_GenericAlias, GenericAlias)):
        origin = field.annotation.__origin__
        args = field.annotation.__args__

        if origin is list:
            child = args[0]
            return _pydantic_list_child_to_arrow(child, field)
    return _pydantic_type_to_arrow_type(field.annotation, field)


def _embedding_vector_to_arrow_type(field: FieldInfo) -> pa.DataType | None:
    """Infer a fixed-size vector type from ``VectorField`` metadata."""
    if not _is_embedding_vector_annotation(field):
        return None

    function = get_extras(field, "vector_column_for")
    return pa.list_(pa.float32(), function.ndims())


def _is_embedding_vector_annotation(field: FieldInfo) -> bool:
    if get_extras(field, "vector_column_for") is None:
        return False

    annotation = _unwrap_optional_annotation(field.annotation)
    if annotation is None:
        annotation = field.annotation
    annotation = _resolve_named_type(annotation)

    origin = getattr(annotation, "__origin__", None)
    args = getattr(annotation, "__args__", ())
    return origin in (list, Sequence) and args == (float,)


def is_nullable(field: FieldInfo) -> bool:
    """Check if a Pydantic FieldInfo is nullable."""
    if _is_embedding_vector_annotation(field):
        return True
    annotation = _resolve_named_type(field.annotation)
    if inspect.isclass(annotation) and issubclass(annotation, pydantic.RootModel):
        return is_nullable(annotation.model_fields["root"])
    if _unwrap_optional_annotation(annotation) is not None:
        return True
    if isinstance(annotation, (_GenericAlias, GenericAlias)):
        origin = annotation.__origin__
        args = annotation.__args__
        if origin == Union:
            if any(typ is type(None) for typ in args):
                return True
    elif sys.version_info >= (3, 10) and isinstance(annotation, types.UnionType):
        args = annotation.__args__
        for typ in args:
            if typ is type(None):
                return True
    elif inspect.isclass(annotation):
        try:
            if issubclass(annotation, FixedSizeListMixin):
                return annotation.nullable()
        except TypeError:
            return False
    return False


def _pydantic_to_field(name: str, field: FieldInfo) -> pa.Field:
    """Convert a Pydantic field to a PyArrow Field."""
    dt = _pydantic_to_arrow_type(field)
    return pa.field(name, dt, is_nullable(field))


def pydantic_to_schema(model: Type[pydantic.BaseModel]) -> pa.Schema:
    """Convert a [Pydantic Model][pydantic.BaseModel] to a
       [PyArrow Schema][pyarrow.Schema].

    A ``NewType`` or a type alias (the ``type`` statement or ``TypeAliasType``) is
    converted like the type it stands for. Recursive and parameterized generic
    aliases are not supported.

    Parameters
    ----------
    model : Type[pydantic.BaseModel]
        The Pydantic BaseModel to convert to Arrow Schema.

    Returns
    -------
    pyarrow.Schema
        The Arrow Schema

    Raises
    ------
    TypeError
        If a field has a type with no Arrow equivalent. A ``Tuple`` field becomes
        an Arrow list, so all its elements must have the same type, as in
        ``Tuple[int, int]`` or ``Tuple[float, ...]``; for a fixed set of fields
        with different types, such as ``Tuple[int, str]``, use a nested
        ``LanceModel`` (an Arrow struct) instead. Enum values must also all
        have the same type.
    ValueError
        If a ``NaiveDatetime`` field specifies a non-``None`` ``tz`` in
        ``json_schema_extra``.

    Examples
    --------

    >>> from typing import List, Optional
    >>> import pydantic
    >>> from lancedb.pydantic import pydantic_to_schema, Vector
    >>> class FooModel(pydantic.BaseModel):
    ...     id: int
    ...     s: str
    ...     vec: Vector(1536)  # fixed_size_list<item: float32>[1536]
    ...     li: List[int]
    ...
    >>> schema = pydantic_to_schema(FooModel)
    >>> assert schema == pa.schema([
    ...     pa.field("id", pa.int64(), False),
    ...     pa.field("s", pa.utf8(), False),
    ...     pa.field("vec", pa.list_(pa.float32(), 1536)),
    ...     pa.field("li", pa.list_(pa.int64()), False),
    ... ])
    """
    fields = _pydantic_model_to_fields(model)
    return pa.schema(fields)


class LanceModel(pydantic.BaseModel):
    """
    A Pydantic Model base class that can be converted to a LanceDB Table.

    Examples
    --------
    >>> import lancedb
    >>> from lancedb.pydantic import LanceModel, Vector
    >>>
    >>> class TestModel(LanceModel):
    ...     name: str
    ...     vector: Vector(2)
    ...
    >>> db = lancedb.connect("./example")
    >>> table = db.create_table("test", schema=TestModel)
    >>> table.add([
    ...     TestModel(name="test", vector=[1.0, 2.0])
    ... ])
    AddResult(version=2)
    >>> table.search([0., 0.]).limit(1).to_pydantic(TestModel)
    [TestModel(name='test', vector=FixedSizeList(dim=2))]
    """

    @classmethod
    def to_arrow_schema(cls):
        """
        Get the Arrow Schema for this model.
        """
        schema = pydantic_to_schema(cls)
        functions = cls.parse_embedding_functions()
        if len(functions) > 0:
            # Prevent circular import
            from .embeddings import EmbeddingFunctionRegistry

            metadata = EmbeddingFunctionRegistry.get_instance().get_table_metadata(
                functions
            )
            schema = schema.with_metadata(metadata)
        return schema

    @classmethod
    def field_names(cls) -> List[str]:
        """
        Get the field names of this model.
        """
        return list(cls.safe_get_fields().keys())

    @classmethod
    def safe_get_fields(cls):
        return cls.model_fields

    @classmethod
    def parse_embedding_functions(cls) -> List["EmbeddingFunctionConfig"]:
        """
        Parse the embedding functions from this model.
        """
        from .embeddings import EmbeddingFunctionConfig

        vec_and_function = []
        for name, field_info in cls.safe_get_fields().items():
            if field_info.exclude is True:
                continue

            func = get_extras(field_info, "vector_column_for")
            if func is not None:
                vec_and_function.append([name, func])

        configs = []
        for vec, func in vec_and_function:
            for source, field_info in cls.safe_get_fields().items():
                if field_info.exclude is True:
                    continue
                src_func = get_extras(field_info, "source_column_for")
                if src_func is func:
                    # note we can't use == here since the function is a pydantic
                    # model so two instances of the same function are ==, so if you
                    # have multiple vector columns from multiple sources, both will
                    # be mapped to the same source column
                    # GH594
                    configs.append(
                        EmbeddingFunctionConfig(
                            source_column=source, vector_column=vec, function=func
                        )
                    )
        return configs


def get_extras(field_info: FieldInfo, key: str) -> Any:
    """Read LanceDB metadata from the mapping form of Pydantic's JSON Schema extras."""
    extras = field_info.json_schema_extra
    return extras.get(key) if isinstance(extras, Mapping) else None


def model_to_dict(
    model: pydantic.BaseModel, *, by_alias: bool | None = None
) -> dict[str, Any]:
    """Convert a Pydantic model to a dictionary.

    Parameters
    ----------
    model : pydantic.BaseModel
        The model instance to convert.
    by_alias : bool, optional
        Passed through to ``model.model_dump(by_alias=...)`` when explicitly
        provided; defaults to ``model.model_dump()`` (respecting the model's
        configured ``serialize_by_alias`` setting).

    Raises
    ------
    ValueError
        If a ``datetime.time`` value has a non-null ``tzinfo``. LanceDB stores
        times as timezone-naive wall-clock values and cannot preserve the offset.
    """
    dumped = (
        model.model_dump() if by_alias is None else model.model_dump(by_alias=by_alias)
    )
    # Most rows need no conversion, so avoid copying them.
    if _is_arrow_ready((dumped,)):
        return dumped
    return _model_value_to_arrow_compatible(dumped)


# Values of exactly these types are left unchanged by
# _model_value_to_arrow_compatible.
_ARROW_READY_TYPES = frozenset(
    {str, int, float, bool, bytes, type(None), date, datetime, timedelta}
)


def _is_arrow_ready(values: Any) -> bool:
    """Whether _model_value_to_arrow_compatible would leave all values unchanged.

    This looks at the values rather than the field annotations, because assignment,
    model_construct(), validators and serializers can all put an Enum, set or time
    in a field that is annotated with a plain type.
    """
    for value in values:
        cls = type(value)
        if cls in _ARROW_READY_TYPES:
            continue
        if cls is dict:
            if _is_arrow_ready(value) and _is_arrow_ready(value.values()):
                continue
        elif cls is list or cls is tuple:
            if _ARROW_READY_TYPES.issuperset(map(type, value)) or _is_arrow_ready(
                value
            ):
                continue
        return False
    return True


def _model_value_to_arrow_compatible(value: Any) -> Any:
    # model_dump() keeps Enum members, and Arrow cannot convert a member of a
    # plain Enum (one without a str or int mixin). Write its value instead,
    # which is what the Arrow type of the field is derived from.
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, time):
        if value.tzinfo is not None:
            raise ValueError(
                "LanceDB supports timezone-naive wall-clock datetime.time values "
                "only; time values with tzinfo cannot be written losslessly. Remove "
                "the timezone offset or store it in a separate field."
            )
        return value
    if isinstance(value, (set, frozenset)):
        # A set is written as a list. Sort it when the elements allow, so that the
        # stored order does not depend on hashing.
        try:
            value = sorted(value)
        except TypeError:
            value = list(value)
    if isinstance(value, dict):
        # Keys of dict fields, which are stored as maps, need the same conversion.
        return {
            _model_value_to_arrow_compatible(k): _model_value_to_arrow_compatible(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        if type(value) is list and _ARROW_READY_TYPES.issuperset(map(type, value)):
            return value
        return [_model_value_to_arrow_compatible(v) for v in value]
    if isinstance(value, tuple):
        if type(value) is tuple and _ARROW_READY_TYPES.issuperset(map(type, value)):
            return value
        return tuple(_model_value_to_arrow_compatible(v) for v in value)
    return value


def restore_stored_row(model: type[pydantic.BaseModel], row: Any) -> Any:
    """Restore UUID values that were stored as strings before model validation.

    Ordinary UUID fields accept the stored string. Strict models, UUID
    literals, UUID-valued enums, and aliases of those types do not, so the
    string is converted back to a ``UUID`` first.
    """
    if not isinstance(row, Mapping) or not hasattr(model, "model_fields"):
        return row
    restored = dict(row)
    for name, field in model.model_fields.items():
        for key in _stored_field_keys(name, field):
            if key in restored:
                restored[key] = _restore_stored_value(field.annotation, restored[key])
    return restored


def _stored_field_keys(name: str, field: FieldInfo) -> list[str]:
    keys = [name]
    for alias in (field.validation_alias, field.alias):
        if isinstance(alias, str) and alias not in keys:
            keys.append(alias)
        elif isinstance(alias, pydantic.AliasChoices):
            for choice in alias.choices:
                if isinstance(choice, str) and choice not in keys:
                    keys.append(choice)
    return keys


def _restore_stored_value(annotation: Any, value: Any) -> Any:
    if value is None:
        return None
    annotation = _resolve_named_type(annotation)
    while get_origin(annotation) is Annotated:
        annotation = _resolve_named_type(get_args(annotation)[0])
    unwrapped = _unwrap_optional_annotation(annotation)
    if unwrapped is not None:
        return _restore_stored_value(unwrapped, value)
    if annotation is uuid.UUID:
        return _uuid_from_stored(value)
    if get_origin(annotation) is Literal:
        return _restore_uuid_literal(annotation, value)
    if inspect.isclass(annotation) and issubclass(annotation, Enum):
        if _enum_stores_uuid(annotation):
            return _uuid_from_stored(value)
        return value
    if inspect.isclass(annotation):
        try:
            is_model = issubclass(annotation, pydantic.BaseModel)
        except TypeError:
            is_model = False
        if is_model and isinstance(value, Mapping):
            return restore_stored_row(annotation, value)
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (list, tuple, set, frozenset, Sequence) and args:
        restored_items = [_restore_stored_value(args[0], item) for item in value]
        if origin is tuple:
            return tuple(restored_items)
        if origin in (set, frozenset):
            return origin(restored_items)
        return restored_items
    if (annotation is dict or origin in (dict, Mapping)) and isinstance(value, Mapping):
        if len(args) != 2:
            return value
        key_type, value_type = args
        return {
            _restore_stored_value(key_type, key): _restore_stored_value(
                value_type, item
            )
            for key, item in value.items()
        }
    return value


def _uuid_from_stored(value: Any) -> Any:
    if isinstance(value, uuid.UUID) or not isinstance(value, str):
        return value
    try:
        return uuid.UUID(value)
    except ValueError:
        return value


def _restore_uuid_literal(annotation: Any, value: Any) -> Any:
    for literal in get_args(annotation):
        if isinstance(literal, uuid.UUID) and _uuid_from_stored(value) == literal:
            return literal
        if (
            isinstance(literal, Enum)
            and isinstance(literal.value, uuid.UUID)
            and _uuid_from_stored(value) == literal.value
        ):
            return literal
    return value


def _enum_stores_uuid(enum_type: type[Enum]) -> bool:
    values = [member.value for member in enum_type]
    return bool(values) and all(isinstance(value, uuid.UUID) for value in values)
