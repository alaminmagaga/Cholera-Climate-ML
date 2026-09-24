(() => {
  const configured = localStorage.getItem('chf-api-base');
  const sameOrigin = /^https?:$/.test(location.protocol);
  const baseUrl = configured || (sameOrigin ? `${location.origin}/api/v1` : 'http://127.0.0.1:8000/api/v1');

  async function request(path, options = {}) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), options.timeout || 12000);
    try {
      const response = await fetch(`${baseUrl}${path}`, {
        method: options.method || 'GET',
        headers: {'Content-Type': 'application/json', ...(options.headers || {})},
        body: options.body ? JSON.stringify(options.body) : undefined,
        signal: controller.signal
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.detail || `API request failed (${response.status})`);
      }
      return await response.json();
    } finally {
      clearTimeout(timeout);
    }
  }

  function dashboardToLegacy(payload) {
    return {
      meta: {
        issueDate: new Date(payload.metadata.issue_date).toLocaleDateString(),
        lastUpdated: new Date(payload.metadata.issue_date).toLocaleString(),
        dataCutoff: new Date(payload.metadata.data_cutoff).toLocaleDateString(),
        targetMonth: payload.metadata.target_month,
        modelVersion: payload.metadata.model_version,
        researchMode: payload.metadata.research_mode,
        notes: payload.metadata.notes
      },
      states: payload.states.map(item => [item.state_name, item.latitude || 0, item.longitude || 0, item.probability, item.risk_level, item.alert_type, item.zone, item.state_code]),
      alerts: payload.alerts.map(item => ({id:item.alert_id,state:item.state,type:item.alert_type,date:new Date(item.issued_at).toLocaleDateString(),priority:item.priority,status:item.status,level:['critical','elevated'].includes(item.risk_level)?'high':'medium',probability:item.probability,riskLevel:item.risk_level})),
      zones: payload.zones.map(item => ({zone:item.zone,score:item.average_probability,level:item.risk_level,critical:item.critical,elevated:item.elevated,watch:item.watch,low:item.low})),
      trend: {
        months: payload.trend.map(item => item.target_month),
        critical: payload.trend.map(item => item.critical),
        elevated: payload.trend.map(item => item.elevated),
        watch: payload.trend.map(item => item.watch),
        low: payload.trend.map(item => item.low)
      },
      drivers: [],
      boundaryUrl: 'https://raw.githubusercontent.com/davetaz/nigeria-map/refs/heads/gh-pages/data/processed/nigeria_regions.json'
    };
  }

  function displayApiState(message, kind = 'info') {
    let banner = document.querySelector('#platformStatusBanner');
    if (!banner) {
      banner = document.createElement('div');
      banner.id = 'platformStatusBanner';
      const container = document.querySelector('.dashboard-container, .page-container');
      if (container) container.prepend(banner);
    }
    banner.className = `platform-status-banner ${kind}`;
    banner.textContent = message;
  }

  window.CHF_API = {
    baseUrl, request, dashboardToLegacy, displayApiState,
    getDashboard: month => request(`/dashboard${month ? `?month=${encodeURIComponent(month)}` : ''}`),
    getMonitoring: () => request('/monitoring'),
    getRiskMap: () => request('/risk-map'),
    getStateProfile: code => request(`/states/${encodeURIComponent(code)}/profile`),
    getAlerts: () => request('/alerts'),
    reviewAlert: (id, body) => request(`/alerts/${encodeURIComponent(id)}/reviews`, {method:'POST',body}),
    getActions: () => request('/preparedness/actions'),
    updateAction: (id, body) => request(`/preparedness/actions/${encodeURIComponent(id)}`, {method:'PATCH',body}),
    getReports: () => request('/reports'),
    updateReport: (id, body) => request(`/reports/${encodeURIComponent(id)}`, {method:'PATCH',body})
  };
})();
