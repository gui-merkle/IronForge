"""Teste de integração da marca e dos ícones sem alterar rotas ou dados."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

from ironforge.config import ROOT
from test_ui_v5_smoke import StubStreamlit


class BrandingUI(StubStreamlit):
    def __init__(self, page):
        super().__init__(page)
        self.images = []
        self.navigation_labels = []
        self.configured_icon = None

    def set_page_config(self, **kwargs):
        self.configured_icon = kwargs.get("page_icon")

    def image(self, image, **kwargs):
        self.images.append(Path(image))

    def radio(self, label, options, **kwargs):
        formatter = kwargs.get("format_func")
        if label == "NAVEGAÇÃO":
            assert formatter is not None
            self.navigation_labels = [formatter(value) for value in options]
            assert self.page in options
        return self.page


@pytest.mark.parametrize("page", ["Início", "Nova análise", "Histórico", "Configurações e diagnóstico"])
def test_navigation_keeps_same_routes_and_adds_icons(monkeypatch, page):
    ui = BrandingUI(page)
    monkeypatch.setitem(sys.modules, "streamlit", ui)
    runpy.run_path(str(ROOT / "src/ironforge/ui/app.py"))
    assert len(ui.navigation_labels) == 4
    assert ui.navigation_labels[0].endswith("Início")
    assert ui.navigation_labels[1].endswith("Nova análise")
    assert ui.navigation_labels[2].endswith("Histórico")
    assert ui.navigation_labels[3].endswith("Configurações e diagnóstico")
    assert all(len(item.split(maxsplit=1)) == 2 for item in ui.navigation_labels)


def test_dashboard_displays_provided_logo(monkeypatch):
    ui = BrandingUI("Início")
    monkeypatch.setitem(sys.modules, "streamlit", ui)
    runpy.run_path(str(ROOT / "src/ironforge/ui/app.py"))
    assert len(ui.images) == 2  # emblema + infografico acima do historico
    assert all(item.is_file() for item in ui.images)
    assert ui.configured_icon == str(ui.images[0])
    assert ui.images[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert ui.images[1].name == "ironforge_criterios_exercicios.png"
    assert ui.images[1].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_logo_contains_transparency():
    import cv2
    path = ROOT / "src/ironforge/ui/assets/ironforge_logo.png"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert image is not None and image.ndim == 3 and image.shape[2] == 4
    alpha = image[:, :, 3]
    assert int(alpha.min()) == 0
    assert int(alpha.max()) == 255
