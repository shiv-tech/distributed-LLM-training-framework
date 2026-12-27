import pytest
import torch


class _RequireAllSelected:
    """Fail CI for missing dependencies, including skips during module collection."""

    def __init__(self):
        self.skipped = set()

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped.add(report.nodeid)

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped.add(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if self.skipped and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        if self.skipped:
            terminalreporter.write_sep("=", "Required checks did not run")
            for name in sorted(self.skipped):
                terminalreporter.write_line(name)


def pytest_addoption(parser):
    parser.addoption(
        "--require-all-selected",
        action="store_true",
        help="Fail when a selected test or a collected module skips",
    )


def pytest_configure(config):
    if config.getoption("--require-all-selected"):
        config.pluginmanager.register(_RequireAllSelected())


def pytest_sessionstart(session):
    torch.set_num_threads(1)
