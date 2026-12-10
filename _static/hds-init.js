/**
 * NASA Horizon Design System (HDS Core) Bridge Script
 *
 * 1. Syncs HDS's `data-hds-palette` attribute ("white" | "dark") on `<html>`
 *    with PyData Sphinx Theme's `data-theme` attribute ("light" | "dark") so
 *    native `[data-hds-palette="dark"]` rules in `hds.min.css` activate
 *    automatically without duplicating `--hds-palette-*` tokens in `custom.css`.
 * 2. Resolves the versioned HDS asset base path from the `<link>` tag injected
 *    by `conf.py` (`hds_version`) and sets `--hds-icon-*` CSS custom properties
 *    on `:root` so `custom.css` never hardcodes the HDS version string.
 */
(function () {
    const root = document.documentElement;

    function syncHdsPalette() {
        root.dataset.hdsPalette = root.dataset.theme === "dark" ? "dark" : "white";
    }

    syncHdsPalette();

    const observer = new MutationObserver(syncHdsPalette);
    observer.observe(root, {
        attributes: true,
        attributeFilter: ["data-theme"],
    });

    const hdsStylesheet = document.querySelector('link[href*="/css/hds.min.css"]');
    if (hdsStylesheet && hdsStylesheet.href) {
        const hdsIcons = {
            "--hds-icon-external-arrow": "arrow-line-diagonal.svg",
            "--hds-icon-download": "download.svg",
            "--hds-icon-menu": "menu.svg",
            "--hds-icon-expand": "expand.svg",
            "--hds-icon-collapse": "collapse.svg",
            "--hds-icon-search": "search.svg",
            "--hds-icon-chevron-left": "arrow-chevron-left.svg",
            "--hds-icon-chevron-right": "arrow-chevron-right.svg",
            "--hds-icon-arrow-left": "arrow-line-left.svg",
            "--hds-icon-arrow-right": "arrow-line-right.svg",
            "--hds-icon-chevron-down": "arrow-chevron-down.svg",
            "--hds-icon-list": "list.svg",
            "--hds-icon-arrow-up": "arrow-line-up.svg",
            "--hds-icon-file-code": "file-code.svg",
            "--hds-icon-file-document": "file-document.svg",
        };

        for (const [cssVar, fileName] of Object.entries(hdsIcons)) {
            const iconUrl = new URL(
                `../assets/img/hds-icons/${fileName}`,
                hdsStylesheet.href
            ).href;
            root.style.setProperty(cssVar, `url("${iconUrl}")`);
        }
    }
})();
