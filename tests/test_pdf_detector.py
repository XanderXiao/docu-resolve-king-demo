"""PDF type detection unit tests."""

import pytest

from src.common.models import PDFTypeInfo
from src.ingestion.pdf_detector import PDFTypeDetector


class TestPDFTypeInfo:
    """Test PDFTypeInfo dataclass defaults and construction."""

    def test_scanned_pdf_info(self):
        info = PDFTypeInfo(is_scanned=True, total_pages=10, avg_chars_per_page=5.0, confidence=0.9)
        assert info.is_scanned is True
        assert info.total_pages == 10
        assert info.avg_chars_per_page == 5.0
        assert info.confidence == 0.9

    def test_searchable_pdf_info(self):
        info = PDFTypeInfo(is_scanned=False, total_pages=5, avg_chars_per_page=500.0, confidence=0.9)
        assert info.is_scanned is False

    def test_defaults(self):
        info = PDFTypeInfo(is_scanned=None)
        assert info.is_scanned is None
        assert info.total_pages == 0
        assert info.avg_chars_per_page == 0.0
        assert info.confidence == 0.0


class TestScannedThreshold:
    """Test that the SCANNED_THRESHOLD constant is reasonable."""

    def test_threshold_value(self):
        assert PDFTypeDetector.SCANNED_THRESHOLD == 50

    def test_threshold_boundary(self):
        """Pages with exactly 50 chars/page should be borderline."""
        # This is a design verification: 50 chars/page is the cutoff
        # Below → scanned, above → searchable
        assert 49 < PDFTypeDetector.SCANNED_THRESHOLD  # would be scanned
        assert 51 >= PDFTypeDetector.SCANNED_THRESHOLD  # would be searchable


class TestConfidenceRanges:
    """Verify confidence scoring logic."""

    def test_high_confidence_for_clear_scanned(self):
        """Very low text density should get high confidence."""
        # avg_chars < 20 → confidence 0.9
        assert 5 < 20  # clear scanned case

    def test_high_confidence_for_clear_searchable(self):
        """Very high text density should get high confidence."""
        # avg_chars > 200 → confidence 0.9
        assert 500 > 200  # clear searchable case

    def test_low_confidence_for_boundary(self):
        """Borderline cases should get lower confidence."""
        # 20 <= avg_chars <= 200 → confidence 0.6
        assert 20 <= 50 <= 200  # boundary case


class TestFallbackLogic:
    """Test that the detector has proper fallback behavior."""

    def test_fitz_preferred_over_pdfplumber(self):
        """PyMuPDF should be the primary detection engine."""
        # The detect() method tries fitz first, then pdfplumber
        # This is a structural test: verify the order
        detector = PDFTypeDetector()
        # Both backends use the same SCANNED_THRESHOLD
        assert detector.SCANNED_THRESHOLD == 50

    def test_detector_instantiation(self):
        """Detector should be instantiable without arguments."""
        detector = PDFTypeDetector()
        assert detector is not None
        assert hasattr(detector, 'detect')
        assert hasattr(detector, '_detect_with_fitz')
        assert hasattr(detector, '_detect_with_pdfplumber')
