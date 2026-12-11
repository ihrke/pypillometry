import shutil
import unittest
import sys
import os
import tempfile
import numpy as np
import pickle
import requests
from unittest.mock import patch, MagicMock
from pypillometry.io import write_file, read_file, read_eyelink, download, get_osf_project_files

TEST_EDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "test.edf")


class TestIO(unittest.TestCase):
    @patch("requests.Session")
    def test_osf_authenticate_success_validation(self, mock_session_cls):
        """osf_authenticate should configure headers and validate token."""
        from pypillometry.io import osf_authenticate

        mock_session = MagicMock()
        mock_session_cls.return_value = mock_session

        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_session.get.return_value = mock_response

        result_session = osf_authenticate("abc123")

        self.assertIs(result_session, mock_session)
        mock_session.headers.update.assert_called_with(
            {"Authorization": "Bearer abc123", "Accept": "application/json"}
        )
        mock_session.get.assert_called_once_with(
            "https://api.osf.io/v2/users/me/",
            timeout=10.0,
        )

    def test_osf_authenticate_reuses_session(self):
        """osf_authenticate should reuse provided session instance."""
        from pypillometry.io import osf_authenticate

        session = requests.Session()
        with patch.object(session, "get") as mock_get:
            mock_response = MagicMock()
            mock_response.raise_for_status.return_value = None
            mock_get.return_value = mock_response

            returned = osf_authenticate("token123", session=session)

        self.assertIs(returned, session)
        self.assertEqual(session.headers["Authorization"], "Bearer token123")

    def test_osf_authenticate_invalid_token(self):
        """osf_authenticate should reject empty tokens."""
        from pypillometry.io import osf_authenticate

        with self.assertRaises(ValueError):
            osf_authenticate("")
        with self.assertRaises(ValueError):
            osf_authenticate("   ")

    @patch("requests.Session")
    def test_osf_authenticate_validation_failure(self, mock_session_cls):
        """HTTP errors during validation should raise ValueError."""
        from pypillometry.io import osf_authenticate

        mock_session = MagicMock()
        mock_session_cls.return_value = mock_session

        error_response = MagicMock()
        error_response.status_code = 403
        http_error = requests.exceptions.HTTPError(response=error_response)

        mock_session.get.return_value.raise_for_status.side_effect = http_error

        with self.assertRaisesRegex(ValueError, "OSF token validation failed"):
            osf_authenticate("badtoken")

    @patch("requests.Session")
    def test_osf_authenticate_request_exception(self, mock_session_cls):
        """General request exceptions should raise ValueError."""
        from pypillometry.io import osf_authenticate

        mock_session = MagicMock()
        mock_session_cls.return_value = mock_session
        mock_session.get.side_effect = requests.exceptions.RequestException("network error")

        with self.assertRaisesRegex(ValueError, "OSF token validation request failed"):
            osf_authenticate("token")

    @patch("requests.Session")
    def test_osf_authenticate_skip_validation(self, mock_session_cls):
        """Setting validate=False should skip network call."""
        from pypillometry.io import osf_authenticate

        mock_session = MagicMock()
        mock_session_cls.return_value = mock_session

        returned = osf_authenticate("token", validate=False)

        self.assertIs(returned, mock_session)
        mock_session.get.assert_not_called()
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.test_data = {
            'array': np.array([1, 2, 3]),
            'string': 'test string',
            'number': 42,
            'dict': {'key': 'value'}
        }
        
    def tearDown(self):
        """Clean up test fixtures."""
        for file in os.listdir(self.temp_dir):
            os.remove(os.path.join(self.temp_dir, file))
        os.rmdir(self.temp_dir)
        
    def test_write_pickle(self):
        """Test writing objects to pickle file."""
        test_file = os.path.join(self.temp_dir, 'test.pkl')
        
        # Test writing different types of objects
        for key, value in self.test_data.items():
            write_file(value, test_file)
            self.assertTrue(os.path.exists(test_file))
            
            # Verify file is not empty
            self.assertGreater(os.path.getsize(test_file), 0)
            
    def test_read_pickle_local(self):
        """Test reading objects from local pickle file."""
        test_file = os.path.join(self.temp_dir, 'test.pkl')
        
        # Test reading different types of objects
        for key, value in self.test_data.items():
            # Write the object
            write_file(value, test_file)
            
            # Read it back
            loaded = read_file(test_file)
            
            # Compare original and loaded object
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, loaded)
            else:
                self.assertEqual(value, loaded)
                
    def test_write_pickle_compressed_by_default(self):
        """write_file writes zstd files by default, plain ones on request."""
        test_file = os.path.join(self.temp_dir, 'test.pkl')
        value = np.zeros(10000)
        write_file(value, test_file)
        with open(test_file, "rb") as f:
            self.assertEqual(f.read(4), b"\x28\xb5\x2f\xfd")
        compressed_size = os.path.getsize(test_file)
        np.testing.assert_array_equal(read_file(test_file), value)

        write_file(value, test_file, compress=False)
        with open(test_file, "rb") as f:
            self.assertEqual(pickle.load(f).shape, value.shape)
        self.assertLess(compressed_size, os.path.getsize(test_file))

    def test_read_pickle_gzip(self):
        """read_file reads gzip-compressed pickle files."""
        import gzip
        test_file = os.path.join(self.temp_dir, 'test.pkl.gz')
        with gzip.open(test_file, "wb") as f:
            pickle.dump(self.test_data["dict"], f)
        self.assertEqual(read_file(test_file), self.test_data["dict"])

    def _fake_download(self, content):
        def fake(url, fname, session=None):
            with open(fname, "wb") as f:
                f.write(content)
            return fname
        return fake

    def test_read_pickle_url(self):
        """Test reading objects from URL."""
        with patch("pypillometry.io.download",
                   side_effect=self._fake_download(pickle.dumps(self.test_data))) as mock_dl:
            loaded = read_file('http://example.com/test.pkl', autodelete=True)
        mock_dl.assert_called_once()
        for key, value in self.test_data.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, loaded[key])
            else:
                self.assertEqual(value, loaded[key])

    def test_read_pickle_invalid_url(self):
        """Test reading invalid pickle data from a URL."""
        with patch("pypillometry.io.download",
                   side_effect=self._fake_download(b'invalid pickle data')):
            with self.assertRaises(pickle.UnpicklingError):
                read_file('http://invalid-url.com/nonexistent.pkl', autodelete=True)
            
    def test_read_pickle_invalid_file(self):
        """Test reading from invalid local file."""
        with self.assertRaises(FileNotFoundError):
            read_file(os.path.join(self.temp_dir, 'nonexistent.pkl'))

    def test_read_eyelink_local_file(self):
        """Test reading EDF file using read_eyelink function."""
        # Get path to test EDF file
        test_edf_path = TEST_EDF
        test_edf_path = os.path.abspath(test_edf_path)
        
        # Skip test if eyelinkio is not available
        try:
            import eyelinkio
        except ImportError:
            self.skipTest("eyelinkio package not available")
        
        # Skip test if test file doesn't exist
        if not os.path.exists(test_edf_path):
            self.skipTest(f"Test EDF file not found at {test_edf_path}")
        
        # Test reading the EDF file
        edf_data = read_eyelink(test_edf_path)
        
        # Basic assertions about the returned object
        self.assertIsNotNone(edf_data, "read_eyelink should return a non-None object")
        
        # Check that it's an eyelinkio object (has expected attributes)
        # These are common attributes that eyelinkio EDF objects typically have
        expected_attrs = ['discrete', 'samples', 'info']
        for attr in expected_attrs:
            if hasattr(edf_data, attr):
                # At least one expected attribute should be present
                break
        else:
            # If none of the expected attributes are found, it might still be valid
            # Just check that it's not a basic type
            self.assertNotIsInstance(edf_data, (str, int, float, list, dict))

    def test_from_eyelink_eyedata(self):
        """from_eyelink gives an EyeData object with pupil and gaze data."""
        try:
            import eyelinkio
        except ImportError:
            self.skipTest("eyelinkio package not available")
        import pypillometry as pp
        obj = pp.EyeData.from_eyelink(TEST_EDF)
        self.assertIs(type(obj), pp.EyeData)
        self.assertGreater(len(obj.tx), 0)
        self.assertEqual(sorted(obj.variables), ["pupil", "x", "y"])

    def test_read_eyelink_url(self):
        """Test reading EDF file from URL using read_eyelink function."""
        try:
            import eyelinkio
        except ImportError:
            self.skipTest("eyelinkio package not available")
        test_edf_path = TEST_EDF
        with open(test_edf_path, "rb") as f:
            content = f.read()

        test_url = "https://example.com/test.edf"
        with patch("pypillometry.io.download",
                   side_effect=self._fake_download(content)) as mock_dl:
            edf_data = read_eyelink(test_url, autodelete=True)
        self.assertEqual(mock_dl.call_args.args[0], test_url)
        self.assertIsNone(mock_dl.call_args.kwargs["session"])
        self.assertIsNotNone(edf_data, "read_eyelink should return a non-None object")

    def test_read_eyelink_nonexistent_file(self):
        """Test reading nonexistent EDF file."""
        # Skip test if eyelinkio is not available
        try:
            import eyelinkio
        except ImportError:
            self.skipTest("eyelinkio package not available")
        
        nonexistent_file = os.path.join(self.temp_dir, 'nonexistent.edf')
        
        # Should raise an exception when trying to read nonexistent file
        with self.assertRaises(Exception):  # Could be FileNotFoundError or eyelinkio-specific error
            read_eyelink(nonexistent_file)

    @patch('pypillometry.io.logging_get_level')
    def test_read_eyelink_logging_levels(self, mock_get_level):
        """Test that read_eyelink respects logging levels."""
        # Skip test if eyelinkio is not available
        try:
            import eyelinkio
        except ImportError:
            self.skipTest("eyelinkio package not available")
        
        # Get path to test EDF file
        test_edf_path = TEST_EDF        
        test_edf_path = os.path.abspath(test_edf_path)
        
        # Skip test if test file doesn't exist
        if not os.path.exists(test_edf_path):
            self.skipTest(f"Test EDF file not found at {test_edf_path}")
        
        # Test with DEBUG level (should show output)
        mock_get_level.return_value = "DEBUG"
        edf_data_debug = read_eyelink(test_edf_path)
        self.assertIsNotNone(edf_data_debug)
        
        # Test with INFO level (should suppress output)
        mock_get_level.return_value = "INFO"
        edf_data_info = read_eyelink(test_edf_path)
        self.assertIsNotNone(edf_data_info)
        
        # Both should return valid data
        self.assertEqual(type(edf_data_debug), type(edf_data_info))

    @patch("pypillometry.io._osf_client_url_to_download_url", return_value="https://files.osf.io/download")
    @patch("tqdm.tqdm")
    def test_download_with_provided_session(self, mock_tqdm, mock_osf_url):
        """download should reuse provided session and respect OSF URL conversion."""
        session = MagicMock()
        response = MagicMock()
        response.headers.get.return_value = "128"
        response.iter_content.return_value = [b"chunk1", b"chunk2"]
        session.get.return_value.__enter__.return_value = response
        session.get.return_value.__exit__.return_value = False

        mock_bar = MagicMock()
        mock_tqdm.return_value.__enter__.return_value = mock_bar

        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            fname = tmp.name

        try:
            result = download("https://osf.io/abc123/download", fname=fname, session=session)
            self.assertEqual(result, fname)
            mock_osf_url.assert_called_once_with("https://osf.io/abc123/download", session=session)
            session.get.assert_called_once_with("https://files.osf.io/download", stream=True)
            mock_bar.update.assert_called()
        finally:
            if os.path.exists(fname):
                os.remove(fname)

    @patch("requests.Session")
    @patch("pypillometry.io._osf_client_url_to_download_url", side_effect=lambda url, session=None: url)
    @patch("tqdm.tqdm")
    def test_download_creates_session_when_missing(self, mock_tqdm, mock_osf_url, mock_session_cls):
        """download should create and close its own session when none supplied."""
        mock_session = MagicMock()
        mock_session_cls.return_value = mock_session

        response = MagicMock()
        response.headers.get.return_value = "0"
        response.iter_content.return_value = []
        mock_session.get.return_value.__enter__.return_value = response
        mock_session.get.return_value.__exit__.return_value = False

        mock_tqdm.return_value.__enter__.return_value = MagicMock()

        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            fname = tmp.name

        try:
            result = download("https://example.com/file.dat", fname=fname)
            self.assertEqual(result, fname)
            mock_osf_url.assert_called_once_with("https://example.com/file.dat", session=None)
            mock_session.get.assert_called_once_with("https://example.com/file.dat", stream=True)
            mock_session.close.assert_called_once()
        finally:
            if os.path.exists(fname):
                os.remove(fname)

    @patch("pypillometry.io._osf_client_url_to_download_url", side_effect=lambda url, session=None: url)
    @patch("tqdm.tqdm")
    def test_download_progress_bar(self, mock_tqdm, mock_osf_url):
        """the bar shows the name without ".part" and has no total for an unknown size"""
        session = MagicMock()
        response = MagicMock()
        response.iter_content.return_value = [b"data"]
        session.get.return_value.__enter__.return_value = response
        session.get.return_value.__exit__.return_value = False
        mock_tqdm.return_value.__enter__.return_value = MagicMock()
        tmpdir = tempfile.mkdtemp()
        try:
            fname = os.path.join(tmpdir, "rec.edf.part")
            for headers, total in [({"content-length": "4"}, 4), ({}, None)]:
                response.headers = headers
                download("https://example.com/rec.edf", fname=fname, session=session)
                kwargs = mock_tqdm.call_args.kwargs
                self.assertEqual(kwargs["desc"], "rec.edf")
                self.assertEqual(kwargs["total"], total)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @patch("pypillometry.io._osf_client_url_to_download_url", side_effect=lambda url, session=None: url)
    def test_download_progress_bar_follows_logging(self, mock_osf_url):
        """no progress bar with logging disabled or a level above INFO"""
        import pypillometry as pp
        from pypillometry.logging import _show_progress, logging_get_level
        level = logging_get_level()
        try:
            pp.logging_set_level("INFO")
            self.assertTrue(_show_progress())
            with pp.nologging():
                self.assertFalse(_show_progress())
            self.assertTrue(_show_progress())
            pp.logging_set_level("WARNING")
            self.assertFalse(_show_progress())
            # the bar of download() is disabled accordingly
            session = MagicMock()
            response = MagicMock()
            response.iter_content.return_value = [b"data"]
            response.headers = {"content-length": "4"}
            session.get.return_value.__enter__.return_value = response
            session.get.return_value.__exit__.return_value = False
            tmpdir = tempfile.mkdtemp()
            try:
                with patch("tqdm.tqdm") as mock_tqdm:
                    mock_tqdm.return_value.__enter__.return_value = MagicMock()
                    download("https://example.com/rec.edf",
                             fname=os.path.join(tmpdir, "rec.edf"), session=session)
                    self.assertTrue(mock_tqdm.call_args.kwargs["disable"])
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
        finally:
            pp.logging_set_level(level)

    def test_edf_dates_independent_of_locale(self):
        """EDF headers have English dates: they are read with the "C" time
        locale, and the locale of the program is restored afterwards"""
        import locale
        import time
        from pypillometry.io import _c_time_locale
        before = locale.setlocale(locale.LC_TIME)
        with _c_time_locale():
            self.assertEqual(locale.setlocale(locale.LC_TIME), "C")
            time.strptime("Fri Feb 14 08:48:33 2020", "%a %b  %d %H:%M:%S %Y")
        self.assertEqual(locale.setlocale(locale.LC_TIME), before)
        with self.assertRaises(RuntimeError), _c_time_locale():
            raise RuntimeError
        self.assertEqual(locale.setlocale(locale.LC_TIME), before)


class TestOSFProjectFiles(unittest.TestCase):
    """get_osf_project_files walks folders and pages and keeps the checksums."""

    def test_listing(self):
        from unittest.mock import MagicMock

        def item(name, kind, **extra):
            links = ({"download": f"https://osf.io/download/{name}/"} if kind == "file"
                     else {"upload": f"https://api/{name}/?kind=file"})
            return {"id": f"osfstorage/{name}", "links": links,
                    "attributes": {"name": name, "kind": kind, "size": 3, **extra}}

        pages = {
            "https://api.osf.io/v2/nodes/abcde/files/osfstorage/": {
                "data": [item("a.txt", "file",
                              extra={"hashes": {"md5": "m", "sha256": "s"}}),
                         item("sub", "folder")],
                "links": {"next": "https://api/page2"}},
            "https://api/page2": {"data": [item("b.txt", "file")], "links": {}},
            "https://api/sub/": {"data": [item("c.txt", "file")], "links": {}},
        }

        def get(url, *args, **kwargs):
            return MagicMock(status_code=200, json=lambda: pages[url])

        with patch("requests.get", side_effect=get):
            files = get_osf_project_files("abcde")
        self.assertEqual(set(files), {"a.txt", "b.txt", os.path.join("sub", "c.txt")})
        self.assertEqual((files["a.txt"]["md5"], files["a.txt"]["sha256"]), ("m", "s"))
        self.assertEqual(files["b.txt"]["sha256"], "")      # OSF gave no hashes


if __name__ == '__main__':
    unittest.main()


def test_failed_write_keeps_existing_file(tmp_path):
    import pypillometry as pp
    d = pp.EyeData(left_pupil=np.arange(10.), sampling_rate=100)
    for name in ("d.pypil", "d.h5"):
        fname = str(tmp_path / name)
        d.write_file(fname)
        bad = d.copy()
        bad.info["bad"] = (lambda x: x) if name.endswith("pypil") else "a\x00b"
        try:
            bad.write_file(fname)
        except Exception:
            pass
        else:
            raise AssertionError("writing should fail")
        np.testing.assert_array_equal(pp.read_file(fname)["left_pupil"], d["left_pupil"])
        assert not os.path.exists(fname + ".part")
