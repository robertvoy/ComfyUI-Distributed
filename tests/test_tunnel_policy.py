import asyncio
import os
from unittest.mock import patch

import pytest
from test_tunnel_lifecycle import tunnel_module


def test_owner_denial_stops_before_install_or_launch(tmp_path):
    with patch.dict(os.environ, {"COMFYUI_DISTRIBUTED_POLICY": str(tmp_path / "missing.json")}), \
            patch.object(tunnel_module, "load_tunnel_state", return_value={}), \
            patch.object(tunnel_module, "ensure_binary", side_effect=AssertionError()) as install, \
            patch.object(tunnel_module.subprocess, "Popen") as launch:
        manager = tunnel_module.CloudflareTunnelManager()
        with pytest.raises(ValueError, match="approval"):
            asyncio.run(manager.start_tunnel())
        install.assert_not_called()
        launch.assert_not_called()
