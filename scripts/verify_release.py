#!/usr/bin/env python3
"""Run static checks on the code repository and optional ScienceDB directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import openpyxl
import yaml

TEXT_EXT = {'.py', '.md', '.yaml', '.yml', '.txt', '.json', '.cff', '.gitignore'}
FORBIDDEN = [
    re.compile(r'/Users/', re.I),
    re.compile(r'/Volumes/', re.I),
    re.compile(r'\b[A-Z]:\\', re.I),
    re.compile(r'ee-qinxl|prefab-glazing|\bhermes\b|\bcodex\b|\bsyncthing\b', re.I),
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
]
PLACEHOLDER = re.compile(r'__[A-Z][A-Z0-9_]+__')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--science-db-dir', type=Path)
    parser.add_argument('--require-identifiers', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    checks = []

    def check(name: str, ok: bool, detail: object = '') -> None:
        checks.append({'name': name, 'pass': bool(ok), 'detail': str(detail)})

    python_files = sorted(repo.rglob('*.py'))
    syntax_errors = []
    for path in python_files:
        if '__pycache__' in path.parts:
            continue
        try:
            compile(path.read_text(encoding='utf-8'), str(path), 'exec')
        except Exception as exc:
            syntax_errors.append(f'{path.relative_to(repo)}: {exc}')
    check('Python syntax', not syntax_errors, '; '.join(syntax_errors) or f'{len(python_files)} files')

    config = yaml.safe_load((repo / 'config.yaml').read_text(encoding='utf-8'))
    zenodo = json.loads((repo / '.zenodo.json').read_text(encoding='utf-8'))
    cff = yaml.safe_load((repo / 'CITATION.cff').read_text(encoding='utf-8'))
    check('Analysis years', config['analysis']['years_cropi'] == [2005, 2025] and config['analysis']['years_pai'] == [2005, 2022])
    check('Metadata title', zenodo['title'] == cff['title'], zenodo['title'])
    check('Metadata version', str(zenodo['version']) == str(cff['version']) == '1.0.0', zenodo['version'])
    check('Metadata licence', zenodo['license'].lower() == cff['license'].lower() == 'mit')
    check('Metadata creator count', len(zenodo['creators']) == len(cff['authors']) == 6)
    check('Metadata creator order', [x['name'] for x in zenodo['creators']] == [f"{x['family-names']}, {x['given-names']}" for x in cff['authors']])
    check('GitHub URL form', str(cff['repository-code']).startswith('https://github.com/') if args.require_identifiers else True, cff['repository-code'])

    leaks = []
    placeholders = []
    for path in repo.rglob('*'):
        if not path.is_file() or '.git' in path.parts or '__pycache__' in path.parts:
            continue
        if path.suffix not in TEXT_EXT and path.name != '.gitignore':
            continue
        if path.resolve() == Path(__file__).resolve():
            continue  # Do not match the scanner's own forbidden-pattern literals.
        text = path.read_text(encoding='utf-8', errors='replace')
        for pattern in FORBIDDEN:
            if pattern.search(text):
                leaks.append(str(path.relative_to(repo)))
        if args.require_identifiers and PLACEHOLDER.search(text):
            placeholders.append(str(path.relative_to(repo)))
    check('No machine paths, credentials or internal tool identifiers', not leaks, sorted(set(leaks)))
    check('No unresolved public metadata placeholders', not placeholders, sorted(set(placeholders)))
    large = [str(p.relative_to(repo)) for p in repo.rglob('*') if p.is_file() and p.stat().st_size > 5_000_000]
    check('No bundled bulk data in code repository', not large, large)

    if args.science_db_dir:
        data = args.science_db_dir.resolve()
        required = [
            'data', 'reference_outputs', 'source_data', 'docs/DATA_DICTIONARY.md',
            'docs/REPRODUCTION_GUIDE.md', 'readme.txt', 'readme_cn.txt',
            'DATA_LICENSE', 'THIRD_PARTY_NOTICES.md', 'MANIFEST.sha256',
        ]
        missing = [name for name in required if not (data / name).exists()]
        check('ScienceDB required structure', not missing, missing)
        counts = {
            'data': len([p for p in (data / 'data').rglob('*') if p.is_file()]),
            'reference_outputs': len([p for p in (data / 'reference_outputs').rglob('*') if p.is_file()]),
            'source_data': len([p for p in (data / 'source_data').rglob('*') if p.is_file() and not p.name.startswith('~$')]),
        }
        check('ScienceDB core file counts', counts == {'data': 842, 'reference_outputs': 47, 'source_data': 11}, counts)
        fig1 = openpyxl.load_workbook(data / 'source_data/Fig1_source_data.xlsx', data_only=True)
        fig3 = openpyxl.load_workbook(data / 'source_data/Fig3_source_data.xlsx', data_only=True)
        check('Fig. 1d has 479 zones', fig1['Fig1d_zone_correlations'].max_row == 480, fig1['Fig1d_zone_correlations'].max_row - 1)
        baseline = fig3['README']['B3'].value
        check('Fig. 3 baseline', '3,431 of 8,327' in baseline, baseline)
        check('Fig. 3 low-Q1 count', fig3['Fig3a_Q1_conditional']['B2'].value == 1522)
        check('Fig. 3 low-Q1 shortfalls', fig3['Fig3a_Q1_conditional']['C2'].value == 838)
        check('Fig. 1c test sheet', 'Fig1c_test' in fig1.sheetnames and abs(fig1['Fig1c_test']['F2'].value - 0.26905224075814493) < 1e-12)
        fig1.close(); fig3.close()
        expected_workbooks = {
            'Fig1_source_data.xlsx', 'Fig2_source_data.xlsx', 'Fig3_source_data.xlsx', 'Fig4_source_data.xlsx',
            'FigS1_source_data.xlsx', 'FigS2_source_data.xlsx', 'FigS3_source_data.xlsx',
            'FigS4_source_data.xlsx', 'FigS5_source_data.xlsx',
            'TableS1_source_data.xlsx', 'TableS2_source_data.xlsx',
        }
        actual_workbooks = {p.name for p in (data / 'source_data').glob('*.xlsx') if not p.name.startswith('~$')}
        check('All main and supplementary Source Data workbooks', actual_workbooks == expected_workbooks, sorted(expected_workbooks - actual_workbooks))
        metadata_errors = []
        for name in expected_workbooks:
            wb = openpyxl.load_workbook(data / 'source_data' / name, read_only=True, data_only=True)
            if not wb.properties.title or not wb.properties.subject or wb.properties.created is None:
                metadata_errors.append(f'{name}: missing descriptive metadata')
            wb.close()
        check('Source Data title, subject and date metadata', not metadata_errors, metadata_errors)
        figs2 = openpyxl.load_workbook(data / 'source_data/FigS2_source_data.xlsx', read_only=True, data_only=True)
        figs5 = openpyxl.load_workbook(data / 'source_data/FigS5_source_data.xlsx', read_only=True, data_only=True)
        table1 = openpyxl.load_workbook(data / 'source_data/TableS1_source_data.xlsx', read_only=True, data_only=True)
        table2 = openpyxl.load_workbook(data / 'source_data/TableS2_source_data.xlsx', read_only=True, data_only=True)
        check('Fig. S2 complete paired-pixel source', figs2['FigS2_paired_pixels'].max_row == 486101)
        check('Fig. S5 complete ROC source', figs5['FigS5_ROC_curves'].max_row == 293 and figs5['FigS5_AUC'].max_row == 5)
        check('Supplementary table dimensions', table1['TableS1'].max_row == 13 and table2['TableS2_top20'].max_row == 21 and table2['TableS2_all50'].max_row == 51)
        figs2.close(); figs5.close(); table1.close(); table2.close()
        office_identity = []
        for path in (data / 'source_data').glob('*.xlsx'):
            if path.name.startswith('~$'):
                continue
            with zipfile.ZipFile(path) as archive:
                if 'docProps/core.xml' not in archive.namelist():
                    continue
                core = archive.read('docProps/core.xml').decode('utf-8', errors='replace')
                for tag in ['dc:creator', 'cp:lastModifiedBy']:
                    match = re.search(rf'<{tag}>(.*?)</{tag}>', core, re.S)
                    if match and match.group(1).strip():
                        office_identity.append(f'{path.name}:{tag}={match.group(1)}')
        check('Source Data Office identity stripped', not office_identity, office_identity)

        manifest = data / 'MANIFEST.sha256'
        if manifest.exists():
            expected = {}
            for line in manifest.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    digest, rel = line.split('  ', 1)
                    expected[rel] = digest
            mismatch = [rel for rel, digest in expected.items() if not (data / rel).exists() or sha256(data / rel) != digest]
            actual = {str(p.relative_to(data)) for p in data.rglob('*') if p.is_file() and p.name != 'MANIFEST.sha256' and '.DS_Store' not in p.name and not p.name.startswith('~$')}
            extra = sorted(actual - set(expected))
            check('ScienceDB manifest hashes', not mismatch, mismatch[:20])
            check('ScienceDB manifest complete', not extra, extra[:20])

    passed = sum(1 for item in checks if item['pass'])
    report = {'status': 'PASS' if passed == len(checks) else 'FAIL', 'passed': passed, 'total': len(checks), 'checks': checks}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return 0 if passed == len(checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
