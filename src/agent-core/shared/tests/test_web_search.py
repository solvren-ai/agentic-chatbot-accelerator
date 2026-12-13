# ---------------------------------------------------------------------------- #
# Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# SPDX-License-Identifier: MIT-0
# ---------------------------------------------------------------------------- #
"""web_search flattens Nova grounding output into text plus deduplicated sources."""

from unittest.mock import MagicMock, patch

from botocore.exceptions import ClientError

from shared import base_registry


def _web(url):
    return {"citationsContent": {"citations": [{"location": {"web": {"url": url}}}]}}


def test_web_search_collects_text_and_sources():
    client = MagicMock()
    client.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {"text": "Rents are $2.50/SF/mo"},
                    _web("https://a.example"),
                    {"text": " on average."},
                    _web("https://a.example"),
                    _web("https://b.example"),
                ]
            }
        }
    }
    with patch.object(base_registry, "get_bedrock_runtime_client", return_value=client):
        out = base_registry.web_search("rent?")
    assert out == (
        f"{base_registry.WEB_RESULT_NOTICE}\n\n"
        "Rents are $2.50/SF/mo on average.\n\nSources:\n"
        "[1] https://a.example\n[2] https://b.example"
    )
    tool_cfg = client.converse.call_args.kwargs["toolConfig"]
    assert tool_cfg == {"tools": [{"systemTool": {"name": "nova_grounding"}}]}


def test_web_search_degrades_on_client_error():
    client = MagicMock()
    client.converse.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "denied"}}, "Converse"
    )
    with patch.object(base_registry, "get_bedrock_runtime_client", return_value=client):
        assert base_registry.web_search("rent?") == "Web search unavailable: denied"


def test_with_current_date_appends_today():
    from datetime import datetime, timezone

    from shared.utils import with_current_date

    today = datetime.now(timezone.utc)
    out = with_current_date("Be helpful.")
    assert out.startswith("Be helpful.\n\nToday's date is ")
    assert f"{today:%B} {today.day}, {today.year}" in out


def test_registered_standard_tool_is_initialized():
    """Non-KB tools in the registry must load, not be skipped as unknown."""
    from unittest.mock import MagicMock

    from shared.base_factory import BaseAgentFactory

    sentinel = object()
    tools = BaseAgentFactory.initialize_custom_tools(
        tools_list=["web_search", "not_registered"],
        tool_parameters={"web_search": {}, "not_registered": {}},
        available_tools={"web_search": {"factory": lambda: sentinel}},
        logger=MagicMock(),
        retrieval_configuration_class=MagicMock(),
    )
    assert tools == [sentinel]


def test_web_search_degrades_on_timeout():
    from botocore.exceptions import ReadTimeoutError

    client = MagicMock()
    client.converse.side_effect = ReadTimeoutError(endpoint_url="https://x")
    with patch.object(base_registry, "get_bedrock_runtime_client", return_value=client):
        assert base_registry.web_search("rent?").startswith("Web search unavailable:")
