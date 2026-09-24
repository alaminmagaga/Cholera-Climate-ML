(() => {
  const qs = (s, root=document) => root.querySelector(s);
  const qsa = (s, root=document) => [...root.querySelectorAll(s)];

  const navigationItems = [
    { page: 'index.html', label: 'Dashboard', icon: 'bi-speedometer2' },
    { page: 'risk-map.html', label: 'Risk Map', icon: 'bi-map' },
    { page: 'state-profile.html', label: 'State Profile', icon: 'bi-bank' },
    { page: 'alerts.html', label: 'Alerts', icon: 'bi-bell', badge: '8' },
    { page: 'preparedness.html', label: 'Preparedness', icon: 'bi-clipboard2-check' },
    { page: 'reports.html', label: 'Reports', icon: 'bi-bar-chart-line' },
    { page: '#data', label: 'Data', icon: 'bi-database' },
    { page: 'model-monitoring.html', label: 'Models', icon: 'bi-graph-up-arrow' },
    { page: '#settings', label: 'Settings', icon: 'bi-gear' }
  ];

  function currentPage() {
    const page = window.location.pathname.split('/').pop();
    return page || 'index.html';
  }

  function navigationLinks(mobile = false) {
    const activePage = currentPage();
    return navigationItems.map(item => {
      const active = item.page === activePage;
      const dismiss = mobile ? ' data-bs-dismiss="offcanvas"' : '';
      const current = active ? ' aria-current="page"' : '';
      const badge = item.badge ? `<span class="nav-badge">${item.badge}</span>` : '';
      return `<a class="sidebar-link${active ? ' active' : ''}" href="${item.page}"${dismiss}${current}><span class="nav-symbol" aria-hidden="true"><i class="bi ${item.icon}"></i></span><span>${item.label}</span>${badge}</a>`;
    }).join('');
  }

  function brandMarkup() {
    return `<div class="brand-block">
      <div class="brand-mark" aria-hidden="true"><svg viewBox="0 0 64 72"><path d="M32 4 55 12v19c0 18-9.8 30.4-23 36C18.8 61.4 9 49 9 31V12L32 4Z" fill="none" stroke="currentColor" stroke-width="3"/><path d="M32 19c8.5 10 11 14.5 11 20a11 11 0 1 1-22 0c0-5.5 2.5-10 11-20Z" fill="#1597d4"/><path d="M25 39c2 4.5 5 6.7 9 6.7 3.2 0 5.7-1.4 7.5-4.2" fill="none" stroke="#102866" stroke-width="2" stroke-linecap="round"/><path d="M16 53h32M19 58h26" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg></div>
      <div class="brand-copy"><strong>Nigeria<br>Cholera Risk<br>Forecast</strong><span>Early Warning.<br>Saves Lives.</span></div>
    </div>`;
  }

  function renderSharedNavigation() {
    const desktop = qs('.app-sidebar');
    if (desktop) {
      desktop.id = 'desktopSidebar';
      desktop.setAttribute('aria-label', 'Main navigation');
      desktop.innerHTML = `${brandMarkup()}
        <nav class="sidebar-nav" aria-label="Primary navigation">${navigationLinks()}</nav>
        <div class="sidebar-meta mt-auto">
          <div class="status-section"><span class="status-kicker"><i class="bi bi-calendar3" aria-hidden="true"></i>&nbsp; Last Updated</span><strong id="sidebarUpdated">May 21, 2025 08:30 WAT</strong></div>
          <div class="status-section"><span class="status-kicker"><i class="bi bi-arrow-repeat" aria-hidden="true"></i>&nbsp; Data Sync Status</span><strong class="status-operational"><i></i> All Systems Operational</strong></div>
        </div>
        <button class="sidebar-collapse" id="collapseSidebar" type="button" aria-label="Collapse sidebar" aria-expanded="true"><span class="collapse-text">Collapse</span><span class="collapse-circle" aria-hidden="true">&lsaquo;</span></button>`;
    }

    const mobile = qs('#mobileNav');
    if (mobile) {
      mobile.setAttribute('aria-labelledby', 'mobileNavLabel');
      mobile.innerHTML = `<div class="offcanvas-header">
          <div class="brand-copy" id="mobileNavLabel"><strong>Nigeria Cholera Risk Forecast</strong><span>Early Warning. Saves Lives.</span></div>
          <button type="button" class="btn-close" data-bs-dismiss="offcanvas" aria-label="Close navigation"></button>
        </div>
        <div class="offcanvas-body"><nav class="sidebar-nav" aria-label="Mobile navigation">${navigationLinks(true)}</nav></div>`;
    }
  }

  function applySidebarTheme(theme) {
    const next = theme === 'blue' ? 'blue' : 'light';
    document.body.dataset.sidebarTheme = next;
    localStorage.setItem('chf-sidebar-theme', next);
    qsa('[data-sidebar-theme-toggle]').forEach(btn => {
      btn.setAttribute('aria-pressed', next === 'blue' ? 'true' : 'false');
      const label = qs('[data-theme-label]', btn);
      if (label) label.textContent = next === 'blue' ? 'Blue sidebar' : 'Light sidebar';
      btn.title = next === 'blue' ? 'Switch sidebar to light' : 'Switch sidebar to blue';
    });
  }

  function initTheme() {
    const saved = localStorage.getItem('chf-sidebar-theme') || 'light';
    applySidebarTheme(saved);
    qsa('[data-sidebar-theme-toggle]').forEach(btn => {
      btn.addEventListener('click', () => {
        applySidebarTheme(document.body.dataset.sidebarTheme === 'blue' ? 'light' : 'blue');
      });
    });
  }

  function initSidebarCollapse() {
    const app = qs('#appShell');
    const btn = qs('#collapseSidebar');
    if (!app || !btn) return;
    btn.addEventListener('click', () => {
      app.classList.toggle('sidebar-is-collapsed');
      const collapsed = app.classList.contains('sidebar-is-collapsed');
      btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
      btn.setAttribute('aria-label', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
      localStorage.setItem('chf-sidebar-collapsed', collapsed ? '1' : '0');
      setTimeout(() => window.dispatchEvent(new Event('resize')), 240);
    });
    if (localStorage.getItem('chf-sidebar-collapsed') === '1') {
      app.classList.add('sidebar-is-collapsed');
      btn.setAttribute('aria-expanded', 'false');
      btn.setAttribute('aria-label', 'Expand sidebar');
    }
  }

  function initMonthSync() {
    qsa('[data-forecast-month]').forEach(select => {
      select.addEventListener('change', e => {
        localStorage.setItem('chf-forecast-month', e.target.value);
        window.dispatchEvent(new CustomEvent('forecast-month-change', {detail:{value:e.target.value, label:e.target.options[e.target.selectedIndex].text}}));
      });
      const saved = localStorage.getItem('chf-forecast-month');
      if (saved && [...select.options].some(o => o.value === saved)) select.value = saved;
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    renderSharedNavigation();
    initTheme();
    initSidebarCollapse();
    initMonthSync();
  });
})();
