import pytest

from lcapy import Circuit


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('spaces', [False, True])
def test_nested_include_directory(tmp_path, direct, spaces):
    sub = tmp_path / ('with spaces' if spaces else 'child')
    sub.mkdir()
    (sub / 'leaf.sch').write_text('R1 1 2 5\n')
    (sub / 'sub.sch').write_text('.include leaf.sch\n')
    (tmp_path / 'sibling.sch').write_text('R2 2 0 5\n')
    main = tmp_path / 'main.sch'
    main.write_text('.include %s/sub.sch\n.include sibling.sch\nV1 1 0 3\n' % sub.name)
    if direct:
        cct = Circuit('.include %s\n' % main)
    else:
        cct = Circuit(str(main))
    assert cct.R1.I.dc.expr == cct.R2.I.dc.expr
    assert 'V1' in cct.elements
