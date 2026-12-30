from sympy import Symbol

from lcapy import expr
from lcapy.state import state
from lcapy.symbolregistry import SymbolRegistry


def test_existing_explicit_symbol_is_returned():
    registry = SymbolRegistry()
    name = 'registryexplicitcustom'
    existing = registry.add_user(name, real=True)
    candidate = Symbol(name, positive=True)
    assert registry.register(name, candidate, kind='expr') is existing
    assert registry[name] is existing
    assert registry.kind(name) == 'user'


def test_delete_and_register_again():
    registry = SymbolRegistry()
    name = 'registrydeletecustom'
    original = Symbol(name, positive=True)
    registry.register(name, original, kind='expr')
    registry.delete(name)
    assert registry.kind(name) == 'unknown'
    replacement = Symbol(name, real=True)
    assert registry.register(name, replacement, kind='expr') is replacement
    assert registry[name] is replacement
    assert registry.kind(name) == 'expr'


def test_reparse_after_deletion():
    registry = state.symbols
    name = 'registryreparsecustom'
    try:
        expr(name)
        assert registry.kind(name) == 'expr'
        registry.delete(name)
        assert registry.kind(name) == 'unknown'
        parsed = expr(name)
        assert registry[name] == parsed.sympy
        assert registry.kind(name) == 'expr'
    finally:
        if name in registry:
            registry.delete(name)
