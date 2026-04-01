"""Data loading utilities for BCI Multi-Agent System.

This module provides data loading functionality for various EEG data formats
and BCI competition datasets.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import mne
import numpy as np


class EEGDataLoader:
    """Loader for EEG data from various formats and datasets."""
    
    def __init__(self) -> None:
        """Initialize the EEG data loader."""
        self.logger = mne.utils.logger
    
    def load_from_file(
        self,
        file_path: Union[str, Path]
    ) -> Dict[str, Any]:
        """Load EEG data from a file.
        
        Supports .edf, .gdf, .fif, and .set file formats.
        
        Args:
            file_path: Path to the EEG data file.
            
        Returns:
            Dictionary containing:
                - data: Raw EEG data as numpy array (n_channels, n_samples)
                - sampling_rate: Sampling frequency in Hz
                - channel_names: List of channel names
                - info: MNE info object
                - raw: MNE Raw object
                
        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is not supported.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        file_ext = path.suffix.lower()
        
        if file_ext == '.edf':
            raw = self._load_edf(path)
        elif file_ext == '.gdf':
            raw = self._load_gdf(path)
        elif file_ext == '.fif':
            raw = self._load_fif(path)
        elif file_ext == '.set':
            raw = self._load_set(path)
        else:
            raise ValueError(
                f"Unsupported file format: {file_ext}. "
                "Supported formats: .edf, .gdf, .fif, .set"
            )
        
        data = raw.get_data()
        sampling_rate = raw.info['sfreq']
        channel_names = raw.info['ch_names']
        
        return {
            "data": data,
            "sampling_rate": sampling_rate,
            "channel_names": channel_names,
            "info": raw.info,
            "raw": raw
        }
    
    def _load_edf(self, file_path: Path) -> mne.io.Raw:
        """Load EDF file.
        
        Args:
            file_path: Path to the EDF file.
            
        Returns:
            MNE Raw object.
        """
        raw = mne.io.read_raw_edf(
            file_path,
            preload=True,
            verbose=False
        )
        return raw
    
    def _load_gdf(self, file_path: Path) -> mne.io.Raw:
        """Load GDF file.
        
        Args:
            file_path: Path to the GDF file.
            
        Returns:
            MNE Raw object.
        """
        raw = mne.io.read_raw_gdf(
            file_path,
            preload=True,
            verbose=False
        )
        return raw
    
    def _load_fif(self, file_path: Path) -> mne.io.Raw:
        """Load FIF file.
        
        Args:
            file_path: Path to the FIF file.
            
        Returns:
            MNE Raw object.
        """
        raw = mne.io.read_raw_fif(
            file_path,
            preload=True,
            verbose=False
        )
        return raw
    
    def _load_set(self, file_path: Path) -> mne.io.Raw:
        """Load EEGLAB .set file.
        
        Args:
            file_path: Path to the .set file.
            
        Returns:
            MNE Raw object.
        """
        raw = mne.io.read_raw_eeglab(
            file_path,
            preload=True,
            verbose=False
        )
        return raw
    
    def load_bci_competition_iv_2a(
        self,
        data_dir: Union[str, Path],
        subject_id: int
    ) -> Dict[str, Any]:
        """Load BCI Competition IV 2a dataset.
        
        Args:
            data_dir: Directory containing the BCI Competition IV 2a dataset.
            subject_id: Subject ID (1-9).
            
        Returns:
            Dictionary containing training and testing data.
            
        Raises:
            FileNotFoundError: If the dataset files are not found.
            ValueError: If subject_id is not in valid range.
        """
        if not 1 <= subject_id <= 9:
            raise ValueError("subject_id must be between 1 and 9")
        
        data_path = Path(data_dir)
        subject_str = f"{subject_id:02d}"
        
        train_file = data_path / f"A{subject_str}T.gdf"
        test_file = data_path / f"A{subject_str}E.gdf"
        
        if not train_file.exists():
            raise FileNotFoundError(f"Training file not found: {train_file}")
        if not test_file.exists():
            raise FileNotFoundError(f"Test file not found: {test_file}")
        
        train_raw = self._load_gdf(train_file)
        test_raw = self._load_gdf(test_file)
        
        train_events, _ = mne.events_from_annotations(train_raw)
        test_events, _ = mne.events_from_annotations(test_raw)
        
        return {
            "train": {
                "raw": train_raw,
                "events": train_events,
                "data": train_raw.get_data(),
                "sampling_rate": train_raw.info['sfreq'],
                "channel_names": train_raw.info['ch_names']
            },
            "test": {
                "raw": test_raw,
                "events": test_events,
                "data": test_raw.get_data(),
                "sampling_rate": test_raw.info['sfreq'],
                "channel_names": test_raw.info['ch_names']
            },
            "subject_id": subject_id
        }
    
    def create_epochs(
        self,
        raw: mne.io.Raw,
        events: np.ndarray,
        tmin: float,
        tmax: float,
        event_id: Optional[Dict[int, str]] = None
    ) -> Dict[str, Any]:
        """Create epochs from raw data and events.
        
        Args:
            raw: MNE Raw object containing the EEG data.
            events: Event array of shape (n_events, 3).
            tmin: Start time before event (in seconds).
            tmax: End time after event (in seconds).
            event_id: Optional dictionary mapping event IDs to labels.
            
        Returns:
            Dictionary containing:
                - data: Epochs data as numpy array (n_epochs, n_channels, n_samples)
                - sampling_rate: Sampling frequency in Hz
                - channel_names: List of channel names
                - events: Event array
                - tmin: Start time of epochs
                - tmax: End time of epochs
                - epochs: MNE Epochs object
        """
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            tmin=tmin,
            tmax=tmax,
            baseline=None,
            preload=True,
            verbose=False
        )
        
        data = epochs.get_data()
        sampling_rate = epochs.info['sfreq']
        channel_names = epochs.info['ch_names']
        
        return {
            "data": data,
            "sampling_rate": sampling_rate,
            "channel_names": channel_names,
            "events": events,
            "tmin": tmin,
            "tmax": tmax,
            "epochs": epochs
        }
    
    def create_epochs_from_file(
        self,
        file_path: Union[str, Path],
        events: np.ndarray,
        tmin: float,
        tmax: float
    ) -> Dict[str, Any]:
        """Create epochs directly from a file.
        
        Args:
            file_path: Path to the EEG data file.
            events: Event array of shape (n_events, 3).
            tmin: Start time before event (in seconds).
            tmax: End time after event (in seconds).
            
        Returns:
            Dictionary containing epochs data and metadata.
        """
        loaded_data = self.load_from_file(file_path)
        raw = loaded_data["raw"]
        
        return self.create_epochs(raw, events, tmin, tmax)
    
    def filter_data(
        self,
        raw: mne.io.Raw,
        l_freq: Optional[float] = None,
        h_freq: Optional[float] = None
    ) -> mne.io.Raw:
        """Apply bandpass filter to raw data.
        
        Args:
            raw: MNE Raw object.
            l_freq: Low cutoff frequency in Hz (None for highpass).
            h_freq: High cutoff frequency in Hz (None for lowpass).
            
        Returns:
            Filtered MNE Raw object.
        """
        raw_filtered = raw.copy().filter(
            l_freq=l_freq,
            h_freq=h_freq,
            method='fir',
            verbose=False
        )
        return raw_filtered
    
    def resample_data(
        self,
        raw: mne.io.Raw,
        new_sfreq: float
    ) -> mne.io.Raw:
        """Resample raw data to new sampling frequency.
        
        Args:
            raw: MNE Raw object.
            new_sfreq: New sampling frequency in Hz.
            
        Returns:
            Resampled MNE Raw object.
        """
        raw_resampled = raw.copy().resample(new_sfreq, verbose=False)
        return raw_resampled
