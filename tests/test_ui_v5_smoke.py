"""Verificacao sintatica de rotas UI com stub, SEM Streamlit/navegador reais."""
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path

import pytest

from ironforge.config import ROOT


class StubStreamlit(types.ModuleType):
    def __init__(self, page):
        super().__init__("streamlit")
        self.page = page
        self.sidebar = self
        self.session_state = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def set_page_config(self, **kwargs):
        pass

    def markdown(self, *args, **kwargs):
        pass

    def caption(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def write(self, *args, **kwargs):
        pass

    def metric(self, *args, **kwargs):
        pass

    def code(self, *args, **kwargs):
        pass

    def data_frame(self, *args, **kwargs):
        pass

    def dataframe(self, *args, **kwargs):
        pass

    def bar_chart(self, *args, **kwargs):
        pass

    def divider(self):
        pass

    def columns(self, spec, **kwargs):
        return [self] * (spec if isinstance(spec, int) else len(spec))

    def tabs(self, names):
        return [self] * len(names)

    def expander(self, *args, **kwargs):
        return self

    def form(self, *args, **kwargs):
        return self

    def radio(self, *args, **kwargs):
        return self.page

    def slider(self, label, min_value, max_value, value, *args, **kwargs):
        return value

    def number_input(self, *args, **kwargs):
        return kwargs["value"]

    def button(self, *args, **kwargs):
        return False

    def form_submit_button(self, *args, **kwargs):
        return False

    def checkbox(self, *args, **kwargs):
        return kwargs.get("value", False)

    def file_uploader(self, *args, **kwargs):
        return None

    def selectbox(self, label, options, **kwargs):
        return options[kwargs.get("index", 0)]


@pytest.mark.parametrize("page",[
    "Início", "Nova análise", "Histórico", "Configurações e diagnóstico",
])
def test_v5_pages_can_build_without_processing_real_video(monkeypatch, page):
    st = StubStreamlit(page)
    if page == "Nova análise":
        st.session_state["chosen_exercise"] = "push_up"
    monkeypatch.setitem(sys.modules,"streamlit",st)
    runpy.run_path(str(ROOT / "src" / "ironforge" / "ui" / "app.py"))
