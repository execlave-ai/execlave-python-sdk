"""Hardening OQ-2: the outage default becomes fail_closed in execlave-sdk 2.0.

Until then an application that never chose gets a FutureWarning; one that
passed either value does not.
"""

import warnings

import pytest

from execlave.client import Execlave

KW = dict(api_key="exe_test_key_0123456789", async_mode=False, enable_control_channel=False)


@pytest.mark.filterwarnings("default::FutureWarning")
def test_unset_outage_option_warns_and_keeps_fail_open():
    with pytest.warns(FutureWarning, match="becomes \"fail_closed\" in execlave-sdk 2.0"):
        exe = Execlave(**KW)
    assert exe.enforcement_on_outage == "fail_open"


@pytest.mark.parametrize("mode", ["fail_open", "fail_closed"])
def test_explicit_outage_option_is_silent(mode):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        exe = Execlave(enforcement_on_outage=mode, **KW)
    assert exe.enforcement_on_outage == mode
