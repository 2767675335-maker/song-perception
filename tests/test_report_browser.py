import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/open_road_report.py'
SPEC = importlib.util.spec_from_file_location('song_report_browser', SCRIPT)
browser = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(browser)


class BrowserReportTests(unittest.TestCase):
    def test_graphical_browser_receives_http_url_not_local_file_preview(self):
        process = MagicMock()
        process.wait.return_value = 0
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(browser.shutil, 'which', return_value='/usr/bin/firefox'):
                with patch.object(browser.subprocess, 'Popen', return_value=process) as launch:
                    browser.open_browser(Path(folder)/'browser.log')
        self.assertEqual(launch.call_args.args[0], ['/usr/bin/firefox', '--new-tab', browser.RESULT_URL])
        self.assertTrue(browser.RESULT_URL.startswith('http://127.0.0.1:'))

    def test_existing_owned_report_service_is_reused(self):
        with patch.object(browser, 'service_identity', return_value=browser.IDENTITY):
            with patch.object(browser.subprocess, 'Popen') as launch:
                browser.start_service(Path('/tmp/unused-song-browser-test.log'))
        launch.assert_not_called()

    def test_desktop_open_failure_is_not_reported_as_success(self):
        process = MagicMock()
        process.wait.return_value = 1
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(browser.shutil, 'which', return_value='/usr/bin/firefox'):
                with patch.object(browser.subprocess, 'Popen', return_value=process):
                    with self.assertRaisesRegex(RuntimeError, '不能启动'):
                        browser.open_browser(Path(folder)/'browser.log')


if __name__ == '__main__':
    unittest.main()
