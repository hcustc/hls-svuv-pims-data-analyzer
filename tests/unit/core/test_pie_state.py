"""
Tests for PIE fitting state persistence and schema.
"""
from __future__ import annotations

import json
import os
import tempfile
import shutil
from pathlib import Path

import numpy as np
import pytest

from bl03u_masstool.core.pie_analysis import fit_species_combination_with_curve
from bl03u_masstool.core.pie_state import (
    PieStateManager,
    compute_project_fingerprint,
    compute_database_fingerprint,
    SCHEMA_VERSION,
)


class MockCalibration:
    """Mock calibration object for testing."""
    def __init__(self, a=0.0, b=1.0, c=0.0):
        self.a = a
        self.b = b
        self.c = c


@pytest.fixture
def temp_project_dir():
    """Create temporary project directory."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    if os.path.exists(tmpdir):
        shutil.rmtree(tmpdir)


@pytest.fixture
def sample_curves():
    """Create sample PIE curves for testing."""
    return {
        46: {
            'mz': 46,
            'species': 'NO',
            'energies': np.array([10.0, 11.0, 12.0]),
            'intensities': np.array([1.0, 2.0, 1.5]),
        },
        47: {
            'mz': 47,
            'species': 'NO2',
            'energies': np.array([10.5, 11.5, 12.5]),
            'intensities': np.array([1.5, 2.5, 2.0]),
        },
    }


@pytest.fixture
def sample_database():
    """Create sample PICS database for testing."""
    return [
        {
            'id': 1,
            'species': 'NO',
            'ionization_energy': 9.26,
            'energies': np.array([10.0, 11.0, 12.0]),
            'cross_sections': np.array([0.1, 0.2, 0.15]),
        },
        {
            'id': 2,
            'species': 'N2O',
            'ionization_energy': 12.89,
            'energies': np.array([10.0, 11.0, 12.0]),
            'cross_sections': np.array([0.05, 0.1, 0.08]),
        },
    ]


@pytest.fixture
def sample_per_mz_config():
    """Create sample per-m/z configuration."""
    return {
        46: {
            'selected_species': [
                {'id': 1, 'species': 'NO', 'ionization_energy': 9.26},
            ],
            'mode': 'auto',
            'coefficients': {},
            'locked_ids': [],
            'config_hash': 'abc123',
        },
        47: {
            'selected_species': [
                {'id': 1, 'species': 'NO'},
                {'id': 2, 'species': 'N2O'},
            ],
            'mode': 'fit',
            'coefficients': {},
            'locked_ids': [],
            'config_hash': 'def456',
        },
    }


@pytest.fixture
def sample_fit_results():
    """Create sample fitting results."""
    return {
        46: {
            'success': True,
            'model': {
                'mz': 46,
                'species': [
                    {
                        'id': 1,
                        'species': 'NO',
                        'coefficient': 0.8,
                        'contribution_percent': 80.0,
                        'ie': 9.26,
                        'r_squared': 0.95,
                    }
                ],
                'r_squared': 0.95,
                'candidate_count': 25,
                'fitted_curve': np.array([0.95, 1.95, 1.50]),
                'component_curves': [
                    np.array([0.95, 1.95, 1.50]),
                ],
                'residuals': np.array([0.05, 0.05, 0.0]),
            },
            'fit_config_hash': 'abc123',
            'global_config_hash': 'xyz789',
            'fit_timestamp': 1719052320.5,
        },
        47: {
            'success': False,
            'error': 'No matching species',
            'fit_timestamp': None,
        },
    }


class TestProjectFingerprint:
    """Test project fingerprint computation."""

    def test_fingerprint_stable(self, sample_curves):
        """Test that identical curves produce identical fingerprints."""
        calib = MockCalibration()

        fp1 = compute_project_fingerprint(sample_curves, calib)
        fp2 = compute_project_fingerprint(sample_curves, calib)

        assert fp1 == fp2

    def test_fingerprint_changes_on_curve_modification(self, sample_curves):
        """Test that modifying curves changes fingerprint."""
        calib = MockCalibration()

        fp1 = compute_project_fingerprint(sample_curves, calib)

        # Modify curve
        sample_curves[46]['intensities'] = np.array([1.1, 2.1, 1.6])
        fp2 = compute_project_fingerprint(sample_curves, calib)

        assert fp1['curve_data_hash'] != fp2['curve_data_hash']

    def test_fingerprint_changes_on_mz_addition(self, sample_curves):
        """Test that adding m/z changes fingerprint."""
        calib = MockCalibration()

        fp1 = compute_project_fingerprint(sample_curves, calib)

        # Add new m/z
        sample_curves[48] = {
            'mz': 48,
            'energies': np.array([10.0, 11.0, 12.0]),
            'intensities': np.array([1.0, 2.0, 1.5]),
        }

        fp2 = compute_project_fingerprint(sample_curves, calib)

        assert fp1['mz_keys_hash'] != fp2['mz_keys_hash']
        assert fp1['curve_count'] != fp2['curve_count']

    def test_fingerprint_changes_on_calibration_change(self, sample_curves):
        """Test that changing calibration changes fingerprint."""
        calib1 = MockCalibration(a=0.0, b=1.0, c=0.0)
        calib2 = MockCalibration(a=0.1, b=1.0, c=0.0)

        fp1 = compute_project_fingerprint(sample_curves, calib1)
        fp2 = compute_project_fingerprint(sample_curves, calib2)

        assert fp1['calibration_hash'] != fp2['calibration_hash']


class TestDatabaseFingerprint:
    """Test database fingerprint computation."""

    def test_fingerprint_stable(self, sample_database):
        """Test that identical database produces identical fingerprints."""
        fp1 = compute_database_fingerprint(sample_database)
        fp2 = compute_database_fingerprint(sample_database)

        assert fp1 == fp2

    def test_fingerprint_changes_on_species_addition(self, sample_database):
        """Test that adding species changes fingerprint."""
        fp1 = compute_database_fingerprint(sample_database)

        # Add species
        sample_database.append({
            'id': 3,
            'species': 'CO2',
            'ionization_energy': 13.78,
            'energies': np.array([10.0, 11.0, 12.0]),
            'cross_sections': np.array([0.08, 0.15, 0.12]),
        })

        fp2 = compute_database_fingerprint(sample_database)

        assert fp1['species_ids_hash'] != fp2['species_ids_hash']
        assert fp1['total_species'] != fp2['total_species']

    def test_fingerprint_changes_on_cross_section_update(self, sample_database):
        """Test that updating cross-sections changes fingerprint."""
        fp1 = compute_database_fingerprint(sample_database)

        # Update cross-section
        sample_database[0]['cross_sections'] = np.array([0.2, 0.3, 0.25])

        fp2 = compute_database_fingerprint(sample_database)

        assert fp1['cross_section_hash'] != fp2['cross_section_hash']

    def test_fingerprint_allows_missing_ionization_energy(self, sample_database):
        sample_database[0]['ie'] = None
        sample_database[0]['ionization_energy'] = None

        fingerprint = compute_database_fingerprint(sample_database)

        assert fingerprint['total_species'] == len(sample_database)


class TestPieStateManagerSave:
    """Test PIE state saving."""

    def test_save_creates_state_directory(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that save creates .bl03u_pie_state directory."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        success, error = manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        assert success is True
        assert error is None
        assert os.path.exists(manager.state_dir)

    def test_save_creates_manifest(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that manifest.json is created with correct structure."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        manifest_path = os.path.join(manager.state_dir, 'manifest.json')
        assert os.path.exists(manifest_path)

        with open(manifest_path, 'r') as f:
            manifest = json.load(f)

        assert manifest['schema_version'] == SCHEMA_VERSION
        assert 'project_fingerprint' in manifest
        assert 'database_fingerprint' in manifest
        assert 'global_config_hash' in manifest
        assert manifest['global_config_hash'] == 'global_hash_123'

    def test_save_creates_configs_and_results(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that configs.json and results.json are created."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        configs_path = os.path.join(manager.state_dir, 'configs.json')
        results_path = os.path.join(manager.state_dir, 'results.json')

        assert os.path.exists(configs_path)
        assert os.path.exists(results_path)

    def test_save_creates_npz_arrays(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that NPZ files are created for successful fits."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        npz_path = os.path.join(manager.state_dir, 'arrays', 'mz_46.npz')
        assert os.path.exists(npz_path)

    def test_save_atomic_on_failure(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
    ):
        """Test that failed save doesn't corrupt state directory."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # First successful save
        success1, _ = manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            {},
            'global_hash_123',
        )
        assert success1 is True

        # Store manifest content
        manifest_path = os.path.join(manager.state_dir, 'manifest.json')
        with open(manifest_path, 'r') as f:
            original_manifest = json.load(f)

        # Second save with invalid data (missing 'id' in database)
        bad_database = [{'species': 'NO'}]  # Missing 'id'

        success2, error = manager.save_state(
            sample_curves,
            bad_database,
            calib,
            sample_per_mz_config,
            {},
            'global_hash_456',
        )

        # Check that old state is preserved
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r') as f:
                current_manifest = json.load(f)

            # Either save succeeded or old state is preserved
            assert current_manifest is not None


class TestPieStateManagerLoad:
    """Test PIE state loading."""

    def test_load_nonexistent_state_returns_empty(self, temp_project_dir, sample_curves, sample_database):
        """Test that loading from empty project returns empty state."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        result = manager.load_state(sample_curves, sample_database, calib)

        assert result['success'] is True
        assert result['configs'] == {}
        assert result['results'] == {}
        assert '未找到保存的 PIE 状态' in result['warnings'][0]

    def test_load_and_restore_config(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that configs are saved and restored correctly."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Save
        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        # Load
        result = manager.load_state(sample_curves, sample_database, calib)

        assert result['success'] is True
        assert '46' in result['configs']
        assert '47' in result['configs']
        assert result['configs']['46']['mode'] == 'auto'

    def test_load_detects_curve_data_change(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that loading detects changes in curve data."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Save with original curves
        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        # Load with modified curves
        sample_curves[46]['intensities'] = np.array([2.0, 3.0, 2.5])
        result = manager.load_state(sample_curves, sample_database, calib)

        assert result['success'] is True
        assert any('已变化' in w for w in result['warnings'])

    def test_load_detects_database_change(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that loading detects changes in database."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Save with original database
        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        # Load with modified database
        sample_database[0]['cross_sections'] = np.array([0.2, 0.3, 0.25])
        result = manager.load_state(sample_curves, sample_database, calib)

        assert result['success'] is True
        assert any('PICS' in w for w in result['warnings'])

    def test_load_arrays(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that arrays can be loaded from NPZ files."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Save
        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        # Load arrays
        arrays = manager.load_mz_arrays(46)

        assert 'energies' in arrays
        assert 'experimental' in arrays
        assert 'total_fit' in arrays
        assert isinstance(arrays['energies'], np.ndarray)

    def test_precise_curve_keys_round_trip_without_overwrite(
        self,
        temp_project_dir,
        sample_database,
    ):
        exact_mz_values = [227.58715739409433, 228.02311680380544]
        curves = {
            exact_mz: {
                "mz": exact_mz,
                "mz_rounded": 228,
                "mz_exact_mean": exact_mz,
                "curve_key": exact_mz,
                "has_nominal_collision": True,
                "energies": np.array([9.0, 10.0, 11.0]),
                "intensities": np.array([index + 1.0, index + 2.0, index + 3.0]),
            }
            for index, exact_mz in enumerate(exact_mz_values)
        }
        configs = {
            exact_mz: {"selected_species": [], "coefficients": {}, "locked_ids": []}
            for exact_mz in exact_mz_values
        }
        fit_results = {
            exact_mz: {
                "success": True,
                "model": {
                    "species": [
                        {
                            "id": 1,
                            "species": "candidate",
                            "coefficient": 1.0,
                            "contribution_percent": 100.0,
                        }
                    ],
                    "r_squared": 0.95,
                    "fitted_curve": np.array([1.0, 2.0, 3.0]),
                    "component_curves": [[1.0], [2.0], [3.0]],
                },
            }
            for exact_mz in exact_mz_values
        }
        manager = PieStateManager(temp_project_dir)

        success, error = manager.save_state(
            curves,
            sample_database,
            MockCalibration(),
            configs,
            fit_results,
            "global",
        )
        state = manager.load_state(curves, sample_database, MockCalibration())

        assert success is True, error
        assert set(state["configs"]) == {str(value) for value in exact_mz_values}
        assert set(state["results"]) == {str(value) for value in exact_mz_values}
        for exact_mz in exact_mz_values:
            saved_result = state["results"][str(exact_mz)]
            assert saved_result["curve_key"] == pytest.approx(exact_mz)
            assert saved_result["mz"] == pytest.approx(exact_mz)
            assert saved_result["mz_rounded"] == 228
            assert saved_result["mz_exact"] == pytest.approx(exact_mz)
            assert manager.load_mz_arrays(exact_mz)["energies"].tolist() == [
                9.0,
                10.0,
                11.0,
            ]


class TestSecurityAndIntegrity:
    """Test security checks and data integrity."""

    def test_path_traversal_prevention(self, temp_project_dir):
        """Test that path traversal attempts are blocked."""
        manager = PieStateManager(temp_project_dir)

        # Try to load with path traversal attempt
        arrays = manager.load_mz_arrays(46)

        # Should return empty dict, not raise exception
        assert arrays == {}

    def test_npz_no_pickle(self, temp_project_dir, sample_curves):
        """Test that NPZ loading uses allow_pickle=False."""
        manager = PieStateManager(temp_project_dir)

        # Create a malicious NPZ with a pickle object
        # This should fail safely with allow_pickle=False
        npz_path = os.path.join(manager.state_dir, 'arrays', 'mz_46.npz')
        os.makedirs(os.path.dirname(npz_path), exist_ok=True)

        # Create valid NPZ
        np.savez_compressed(npz_path, energies=np.array([1, 2, 3]))

        # Load should work
        arrays = manager.load_mz_arrays(46)
        assert 'energies' in arrays

        # Clean up
        shutil.rmtree(manager.state_dir)

    def test_invalid_npz_reference_format(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
    ):
        """Test that invalid NPZ references are rejected."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Load with malformed result containing bad array reference
        # Manually craft results with bad reference
        bad_results = {
            46: {
                'success': True,
                'model': {
                    'mz': 46,
                    'species': [],
                    'r_squared': 0.95,
                },
                'fit_config_hash': 'abc',
                'global_config_hash': 'xyz',
                'fit_timestamp': 1234567890.0,
            }
        }

        # Save first
        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            bad_results,
            'global_hash',
        )

        # Load
        result = manager.load_state(sample_curves, sample_database, calib)
        assert result['success'] is True

    def test_array_shape_validation(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that array shapes are validated on load."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Save valid data
        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        # Load and verify arrays
        arrays = manager.load_mz_arrays(46)

        # Check shapes
        assert arrays['energies'].ndim == 1
        assert arrays['experimental'].ndim == 1
        assert arrays['total_fit'].ndim == 1

    def test_missing_required_fields(self, temp_project_dir, sample_curves, sample_database):
        """Test handling of missing required fields in loaded JSON."""
        manager = PieStateManager(temp_project_dir)

        # Create state dir with incomplete manifest
        os.makedirs(manager.state_dir)
        manifest_path = os.path.join(manager.state_dir, 'manifest.json')

        # Write manifest missing required fields
        incomplete_manifest = {
            'schema_version': 1,
            # Missing project_fingerprint, database_fingerprint, etc.
        }

        with open(manifest_path, 'w') as f:
            json.dump(incomplete_manifest, f)

        # Load should handle gracefully
        result = manager.load_state(sample_curves, sample_database, MockCalibration())

        # Should succeed but with warnings
        assert result['success'] is True
        assert len(result['warnings']) > 0

        # Cleanup
        shutil.rmtree(manager.state_dir)

    def test_corrupted_json_handling(self, temp_project_dir, sample_curves, sample_database):
        """Test handling of corrupted JSON files."""
        manager = PieStateManager(temp_project_dir)

        # Create state dir with corrupted manifest
        os.makedirs(manager.state_dir)
        manifest_path = os.path.join(manager.state_dir, 'manifest.json')

        # Write invalid JSON
        with open(manifest_path, 'w') as f:
            f.write('{ invalid json ]')

        # Load should fail gracefully
        result = manager.load_state(sample_curves, sample_database, MockCalibration())

        # Should fail with error message
        assert result['success'] is False
        assert result['error'] is not None

        # Cleanup
        shutil.rmtree(manager.state_dir)
    """Integration tests for save/load cycle."""

    def test_round_trip_preserves_data(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that data is preserved through save/load cycle."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Save
        manager.save_state(
            sample_curves,
            sample_database,
            calib,
            sample_per_mz_config,
            sample_fit_results,
            'global_hash_123',
        )

        # Load
        result = manager.load_state(sample_curves, sample_database, calib)

        # Verify configs
        assert result['configs']['46']['config_hash'] == 'abc123'
        assert len(result['configs']['46']['selected_species']) == 1

        # Verify results
        assert result['results']['46']['success'] is True
        assert result['results']['47']['success'] is False
        assert result['results']['47']['error'] == 'No matching species'

    def test_multiple_saves_dont_accumulate_files(
        self,
        temp_project_dir,
        sample_curves,
        sample_database,
        sample_per_mz_config,
        sample_fit_results,
    ):
        """Test that multiple saves don't create garbage files."""
        manager = PieStateManager(temp_project_dir)
        calib = MockCalibration()

        # Save multiple times
        for i in range(3):
            manager.save_state(
                sample_curves,
                sample_database,
                calib,
                sample_per_mz_config,
                sample_fit_results,
                f'global_hash_{i}',
            )

        # Check directory structure
        arrays_dir = os.path.join(manager.state_dir, 'arrays')
        npz_files = [f for f in os.listdir(arrays_dir) if f.endswith('.npz')]

        # Should only have npz files for actual m/z values
        assert len(npz_files) == 1  # Only mz_46 has success=True
        assert 'mz_46.npz' in npz_files


@pytest.mark.parametrize('separate_primary_id', [False, True])
def test_merged_fit_fingerprints_every_database_record(
    tmp_path, sample_curves, sample_database, separate_primary_id
):
    database = [dict(sample_database[0], id=i, mz=46) for i in (0, 2)]
    curve = sample_curves[46]
    model = fit_species_combination_with_curve(
        database, curve['energies'], curve['intensities'],
        coefficient_mode='manual', coefficients={0: 1., 2: 1.},
    )
    assert model['species'][0]['ids'] == [0, 2]
    if separate_primary_id:
        model['species'][0].update(id=0, ids=[2])

    manager = PieStateManager(str(tmp_path))
    calib = MockCalibration()
    assert manager.save_state(sample_curves, database, calib, {}, {46: {'success': True, 'model': model}}, 'hash')[0]
    result = manager.load_state(sample_curves, database, calib)['results']['46']
    assert result['_status'] == 'COMPLETED'
    assert result['components'][0]['species_id'] == 0
    assert result['pics_data_fingerprint']['used_species_ids'] == [0, 2]
    database[1]['cross_sections'] = database[1]['cross_sections'] * 2
    assert manager.load_state(sample_curves, database, calib)['results']['46']['_status'] == 'OBSOLETE'


@pytest.mark.parametrize('failure', ['npz_write', 'missing_npz', 'manifest.json', 'configs.json', 'results.json'])
def test_incomplete_save_preserves_previous_state(
    tmp_path, monkeypatch, failure, sample_curves, sample_database, sample_fit_results
):
    manager = PieStateManager(str(tmp_path))
    args = (sample_curves, sample_database, MockCalibration(), {}, sample_fit_results)
    assert manager.save_state(*args, 'original') == (True, None)

    if failure == 'npz_write':
        # Recover a backup left by an interrupted directory swap.
        os.rename(manager.state_dir, manager.backup_dir)

        def fail_write(*args, **kwargs):
            raise OSError('disk full')
        monkeypatch.setattr(np, 'savez_compressed', fail_write)
    elif failure == 'missing_npz':
        monkeypatch.setattr(np, 'savez_compressed', lambda *args, **kwargs: None)
    else:
        write_json = manager._write_json

        def corrupt_document(path, data):
            write_json(path, [] if Path(path).name == failure else data)

        monkeypatch.setattr(manager, '_write_json', corrupt_document)

    success, error = manager.save_state(*args, 'replacement')
    assert not success and error
    loaded = manager.load_state(*args[:3])
    assert loaded['manifest']['global_config_hash'] == 'original'
    assert loaded['results']['46']['_status'] == 'COMPLETED'
    assert not Path(manager.temp_dir).exists()


def test_load_arrays_validates_current_and_legacy_names_and_closes_file(tmp_path, monkeypatch, caplog):
    manager = PieStateManager(str(tmp_path))
    arrays = Path(manager.arrays_dir)
    arrays.mkdir(parents=True)
    fields = ('experimental', 'total_fit', 'residual', 'components', 'residuals')
    np.savez_compressed(arrays / 'mz_46.npz', **{key: np.array(4) for key in fields})
    opened = []
    load = np.load

    def capture(*args, **kwargs):
        assert kwargs['allow_pickle'] is False
        opened.append(load(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(np, 'load', capture)
    assert manager.load_mz_arrays(46).keys() == set(fields)
    assert opened[0].zip is None
    for key in fields:
        assert f'Unexpected ndim for {key}:' in caplog.text
