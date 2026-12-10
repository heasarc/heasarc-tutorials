/**
 * NASA Horizon Design System (HDS Core) Bridge Script
 *
 * 1. Syncs HDS's `data-hds-palette` attribute ("white" | "dark") on `<html>`
 *    with PyData Sphinx Theme's `data-theme` attribute ("light" | "dark") so
 *    native `[data-hds-palette="dark"]` rules in `hds.min.css` activate
 *    automatically without duplicating `--hds-palette-*` tokens in `custom.css`.
 * 2. Resolves the versioned HDS asset base path from the `<link>` tag injected
 *    by `conf.py` (`hds_version`) and sets `--hds-icon-external-arrow` on `:root`
 *    so `custom.css` never hardcodes the HDS version string.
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
        const arrowIconUrl = new URL(
            "../assets/img/hds-icons/arrow-line-diagonal.svg",
            hdsStylesheet.href
        ).href;
        root.style.setProperty("--hds-icon-external-arrow", `url("${arrowIconUrl}")`);
    }
})();
