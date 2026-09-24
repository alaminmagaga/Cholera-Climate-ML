
(() => {
  const qs = s => document.querySelector(s);
  const qsa = s => [...document.querySelectorAll(s)];

  const templates = [
    {name:'National monthly forecast bulletin',description:'Comprehensive national outlook with risk map, alerts and actions',audience:'Federal agencies, partners, donors',draft:4,reviewed:7,approved:9,scope:'National',sections:['Risk probabilities','National risk map','Top alerts','Preparedness actions','Data quality note','Model/version metadata']},
    {name:'State risk brief',description:'Detailed risk summary for a single state',audience:'State EOCs, state health ministries',draft:4,reviewed:3,approved:5,scope:'State',sections:['State probability','24-month history','Key drivers','Neighbouring-state activity','Alerts','Preparedness recommendations']},
    {name:'Geopolitical-zone summary',description:'Risk overview and comparison across zones',audience:'Zonal coordinators, partners',draft:2,reviewed:4,approved:4,scope:'Zone',sections:['Zone ranking','State distribution','Cross-border signals','Priority alerts','Recommended actions']},
    {name:'Alert review and action report',description:'Summary of alerts, validation, and actions taken',audience:'Surveillance teams, EOCs',draft:3,reviewed:2,approved:4,scope:'Multi-state',sections:['Alert status','Review decisions','Action queue','Implementation progress','Audit events']},
    {name:'Model and data-quality report',description:'Model performance and data-quality assessment',audience:'Analysts, technical stakeholders',draft:1,reviewed:2,approved:4,scope:'National',sections:['Model version','Performance metrics','Calibration','Data completeness','Missingness','Drift/monitoring']}
  ];
  let reports = [
    {id:'RPT-2025-0050',template:'National monthly forecast bulletin',scope:'National',target:'Jun 2025',issue:'May 20, 2025',model:'CRF v2.1.0',status:'Draft',analyst:'Aminu Bello',updated:'May 20, 2025 14:30'},
    {id:'RPT-2025-0049',template:'State risk brief',scope:'Borno',target:'Jun 2025',issue:'May 19, 2025',model:'CRF v2.1.0',status:'Approved',analyst:'Fatima Abubakar',updated:'May 20, 2025 09:15'},
    {id:'RPT-2025-0048',template:'Geopolitical-zone summary',scope:'North East',target:'Jun 2025',issue:'May 19, 2025',model:'CRF v2.0.9',status:'Approved',analyst:'Aminu Bello',updated:'May 19, 2025 16:45'},
    {id:'RPT-2025-0047',template:'Alert review and action report',scope:'National',target:'May 2025',issue:'May 17, 2025',model:'CRF v2.1.0',status:'Reviewed',analyst:'Aisha Nuru',updated:'May 20, 2025 12:20'},
    {id:'RPT-2025-0046',template:'Model and data-quality report',scope:'National',target:'May 2025',issue:'May 16, 2025',model:'CRF v2.0.9',status:'Reviewed',analyst:'Chiara Nwosu',updated:'May 17, 2025 10:05'}
  ];
  let selected = templates[0];
  let status = 'Draft';
  let activeReportId = null;
  const fromApi=r=>({id:r.report_id,template:r.template,scope:r.scope,target:r.target_month,issue:new Date(r.updated_at).toLocaleDateString(),model:r.model_run_id,status:r.status,analyst:r.created_by,updated:new Date(r.updated_at).toLocaleString()});

  const statusBadge = s => `<span class="badge-soft ${s==='Draft'?'orange':s==='Reviewed'?'purple':'green'}">${s}</span>`;

  function renderTemplates(){
    qs('#templateRows').innerHTML = templates.map((t,i)=>`<tr data-template="${i}" class="${selected===t?'selected':''}">
      <td>${i+1}</td><td><strong>${t.name}</strong></td><td>${t.description}</td><td>${t.audience}</td>
      <td><div class="mini-status-set"><span class="mini-status draft">Draft ${t.draft}</span><span class="mini-status reviewed">Reviewed ${t.reviewed}</span><span class="mini-status approved">Approved ${t.approved}</span></div></td>
      <td><button class="generate-report-button" data-generate="${i}">Generate Report</button></td></tr>`).join('');
    qsa('#templateRows tr[data-template]').forEach(tr=>tr.addEventListener('click',e=>{
      if(e.target.closest('button')) return;
      selected=templates[+tr.dataset.template]; renderTemplates(); renderSelected();
    }));
    qsa('[data-generate]').forEach(btn=>btn.addEventListener('click',e=>{
      e.stopPropagation(); selected=templates[+btn.dataset.generate]; status='Draft'; renderTemplates(); renderSelected(); window.scrollTo({top:document.querySelector('.report-builder').offsetTop-20,behavior:'smooth'});
    }));
  }
  function renderSelected(){
    qs('#selectedTemplateName').textContent = selected.name.replace(/\b\w/g,m=>m.toUpperCase());
    qs('#selectedTemplateSubtitle').textContent = selected.name.replace(/\b\w/g,m=>m.toUpperCase());
    qs('#reportMeta').innerHTML = [
      ['Forecast Issue Date','May 20, 2025'],['Target Month','June 2025'],['Geographic Scope',selected.scope],['Model Version','CRF v2.1.0'],['Data Cutoff Date','May 19, 2025'],
      ['Limitations','Forecast based on surveillance data available at cutoff; late reports may change retrospective estimates.']
    ].map(([k,v])=>`<div class="report-meta-line"><span>${k}</span><strong>${v}</strong></div>`).join('');
    const colors=['#ef2e2e','#f97316','#145ee8','#16a34a','#7c3aed','#64748b'];
    qs('#reportContent').innerHTML = selected.sections.map((s,i)=>`<div class="report-content-item"><i style="background:${colors[i%colors.length]}"></i>${s}</div>`).join('');
    updateStatus();
  }
  function updateStatus(){
    const badge=qs('#reportStatusBadge');
    badge.className=`badge-soft ${status==='Draft'?'orange':status==='Reviewed'?'purple':'green'}`;
    badge.textContent=status;
    qs('#workflowCurrentStatus').innerHTML=statusBadge(status);
  }
  function renderReports(){
    const tf=qs('#reportTemplateFilter').value, sf=qs('#reportStatusFilter').value;
    const rows=reports.filter(r=>(tf==='all'||r.template===tf)&&(sf==='all'||r.status===sf));
    qs('#generatedReportsBody').innerHTML=rows.map(r=>`<tr><td><strong>${r.id}</strong></td><td>${r.template}</td><td>${r.scope}</td><td>${r.target}</td><td>${r.issue}</td><td>${r.model}</td><td>${statusBadge(r.status)}</td><td>${r.analyst}</td><td>${r.updated}</td></tr>`).join('') || `<tr><td colspan="9" class="text-center py-4">No reports match the active filters.</td></tr>`;
  }
  function addAudit(action,detail,user='Aminu Bello'){
    const tbody=qs('#reportAuditBody');
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>May 21, 2025 ${new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}</td><td>RPT-2025-0051</td><td>${action}</td><td>${user}</td><td>${detail}</td>`;
    tbody.prepend(tr);
  }
  async function persistStatus(next){
    status=next;
    if(activeReportId){const result=await window.CHF_API.updateReport(activeReportId,{status:next,actor:'Platform Analyst'});status=result.status;const report=reports.find(r=>r.id===activeReportId);if(report)report.status=status;}
    updateStatus();renderReports();
  }
  function init(){
    renderTemplates();renderSelected();renderReports();
    qs('#reportTemplateFilter').addEventListener('change',renderReports);
    qs('#reportStatusFilter').addEventListener('change',renderReports);
    qs('#saveDraft').addEventListener('click',async()=>{try{await persistStatus('Draft');addAudit('Saved Draft','Draft report updated and version snapshot recorded.');}catch(error){alert(error.message);}});
    qs('#sendReview').addEventListener('click',async()=>{try{await persistStatus('Reviewed');addAudit('Sent for Review','Report submitted to technical reviewer.');}catch(error){alert(error.message);}});
    qs('#approveReport').addEventListener('click',async()=>{try{await persistStatus('Approved');addAudit('Approved','Report approved and eligible for controlled distribution.','Platform Analyst');}catch(error){alert(error.message);}});
    qs('#previewReport').addEventListener('click',()=>alert('Preview hook ready. Recommended production behavior: render the exact report version that will be reviewed/exported, including issue date, data cutoff, model version and limitations.'));
  }
  document.addEventListener('DOMContentLoaded',async()=>{
    try{const records=await window.CHF_API.getReports();reports=records.map(fromApi);activeReportId=reports[0]?.id||null;status=reports[0]?.status||'Draft';window.CHF_API.displayApiState('Live research workflow: report status transitions are stored in the platform database.','warning');}
    catch(error){window.CHF_API.displayApiState(`API unavailable; showing demonstration reports. ${error.message}`,'error');}
    init();
  });
})();
