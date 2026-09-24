(() => {
  let alerts=[
    {id:'ALERT-2025-1782',state:'Borno',type:'Cholera Emergence',risk:'High',prob:.87,status:'New',deadline:'May 21, 2025',trigger:'Cases + climate threshold exceeded',dq:'Good',model:'v2.5.1',reviewer:'Unassigned',issued:'May 21, 2025 06:10 WAT'},
    {id:'ALERT-2025-1781',state:'Sokoto',type:'WASH Gap',risk:'Medium',prob:.82,status:'Under Review',deadline:'May 24, 2025',trigger:'WASH infrastructure gap above threshold + recent cases detected',dq:'Medium',model:'v2.5.1',reviewer:'Aisha Ibrahim',issued:'May 21, 2025 06:15 WAT'},
    {id:'ALERT-2025-1779',state:'Kano',type:'Water Contamination',risk:'High',prob:.78,status:'Verified',deadline:'May 20, 2025',trigger:'Water quality signal + active transmission',dq:'Good',model:'v2.5.1',reviewer:'Musa Bello',issued:'May 20, 2025 12:45 WAT'},
    {id:'ALERT-2025-1776',state:'Yobe',type:'Rainfall Anomaly',risk:'Medium',prob:.71,status:'Action Initiated',deadline:'May 20, 2025',trigger:'Rainfall anomaly above seasonal threshold',dq:'Good',model:'v2.5.1',reviewer:'Fatima Umar',issued:'May 20, 2025 09:20 WAT'},
    {id:'ALERT-2025-1773',state:'Bauchi',type:'Cholera Emergence',risk:'Medium',prob:.69,status:'Monitoring',deadline:'May 23, 2025',trigger:'Emergence probability crossed watch threshold',dq:'Good',model:'v2.5.1',reviewer:'Aisha Ibrahim',issued:'May 19, 2025 15:02 WAT'},
    {id:'ALERT-2025-1769',state:'Gombe',type:'WASH Gap',risk:'Medium',prob:.66,status:'New',deadline:'May 24, 2025',trigger:'Sanitation coverage below alert threshold',dq:'Medium',model:'v2.5.1',reviewer:'Unassigned',issued:'May 19, 2025 08:40 WAT'},
    {id:'ALERT-2025-1764',state:'Lagos',type:'Water Contamination',risk:'Low',prob:.64,status:'Under Review',deadline:'May 25, 2025',trigger:'Water contamination signal detected',dq:'Good',model:'v2.5.1',reviewer:'Tunde Ade',issued:'May 18, 2025 17:25 WAT'},
    {id:'ALERT-2025-1761',state:'Adamawa',type:'Rainfall Anomaly',risk:'Medium',prob:.61,status:'New',deadline:'May 25, 2025',trigger:'Rainfall anomaly + vulnerability score',dq:'Good',model:'v2.5.1',reviewer:'Unassigned',issued:'May 18, 2025 11:12 WAT'},
    {id:'ALERT-2025-1758',state:'Rivers',type:'WASH Gap',risk:'Low',prob:.60,status:'Verified',deadline:'May 25, 2025',trigger:'WASH structural vulnerability',dq:'Good',model:'v2.5.1',reviewer:'Grace Peter',issued:'May 18, 2025 07:45 WAT'}
  ];
  const qs=s=>document.querySelector(s);
  const statusClass=s=>s==='New'?'blue':s==='Under Review'?'amber':s==='Verified'?'green':s==='Action Initiated'?'purple':s==='Monitoring'?'orange':'gray';
  const riskClass=s=>s==='High'?'red':s==='Medium'?'amber':'green';
  let selected=alerts[1];
  const formatDate=value=>value?new Date(value).toLocaleDateString():'—';
  const fromApi=a=>({id:a.alert_id,state:a.state_name,type:a.alert_type,risk:['critical','elevated'].includes(a.risk_level)?'High':a.risk_level==='watch'?'Medium':'Low',prob:a.risk_probability,status:a.status,deadline:formatDate(a.review_deadline),trigger:a.justification||'Forecast probability crossed the configured research threshold',dq:'Validated',model:'catboost-retrospective-v1',reviewer:a.reviewer||'Unassigned',issued:formatDate(a.issued_at)});
  function renderSummary(){
    const counts=alerts.reduce((result,item)=>{result[item.status]=(result[item.status]||0)+1;return result;},{});
    document.querySelectorAll('.alert-count').forEach((card,index)=>{const label=card.querySelector('span').textContent;card.querySelector('strong').textContent=index===0?alerts.length:(counts[label]||0);});
  }

  function visibleAlerts(){
    const q=(qs('#alertSearch').value||'').trim().toLowerCase();
    const type=qs('#filterType').value, level=qs('#filterLevel').value;
    return alerts.filter(a=>(!q||`${a.id} ${a.state} ${a.type}`.toLowerCase().includes(q))&&(type==='all'||a.type===type)&&(level==='all'||a.risk===level));
  }

  function renderRows(){
    const rows=visibleAlerts();
    qs('#alertCountLabel').textContent=`(${rows.length})`;
    qs('#paginationText').textContent=rows.length?`Showing 1 to ${Math.min(rows.length,8)} of ${rows.length} entries`:'No matching alerts';
    qs('#alertRows').innerHTML=rows.map(a=>`<tr data-id="${a.id}" class="${a.id===selected.id?'selected':''}"><td>${a.id}</td><td>${a.state}</td><td>${a.type}</td><td><span class="badge-soft ${riskClass(a.risk)}">${a.risk}</span></td><td>${a.prob.toFixed(2)}</td><td><span class="badge-soft ${statusClass(a.status)}">${a.status}</span></td><td>${a.deadline}</td></tr>`).join('');
    document.querySelectorAll('#alertRows tr').forEach(tr=>tr.addEventListener('click',()=>{selected=alerts.find(a=>a.id===tr.dataset.id)||selected;renderRows();renderSelected();if(window.innerWidth<1200)qs('#reviewPanel').scrollIntoView({behavior:'smooth',block:'start'});}));
  }

  function renderSelected(){
    qs('#selectedId').textContent=selected.id;
    qs('#selectedStatus').textContent=selected.status;
    qs('#selectedStatus').className=`badge-soft ${statusClass(selected.status)}`;
    qs('#selectedDetails').innerHTML=`
      <div class="detail-line"><span>Forecast Horizon</span><strong>1-Month</strong></div>
      <div class="detail-line"><span>Forecast Month</span><strong>May 2025</strong></div>
      <div class="detail-line"><span>State</span><strong>${selected.state}</strong></div>
      <div class="detail-line"><span>Alert Type</span><strong>${selected.type}</strong></div>
      <div class="detail-line"><span>Probability</span><strong>${selected.prob.toFixed(2)}</strong></div>
      <div class="detail-line"><span>Risk Level</span><strong><span class="badge-soft ${riskClass(selected.risk)}">${selected.risk}</span></strong></div>
      <div class="detail-line"><span>Data Quality</span><strong>${selected.dq}</strong></div>
      <div class="detail-line"><span>Model Version</span><strong>${selected.model}</strong></div>
      <div class="detail-line" style="grid-column:1/-1"><span>Alert Trigger</span><strong>${selected.trigger}</strong></div>
      <div class="detail-line"><span>Assigned Reviewer</span><strong>${selected.reviewer}</strong></div>
      <div class="detail-line"><span>Date Issued</span><strong>${selected.issued}</strong></div>`;
  }

  function initFilters(){
    ['#alertSearch','#filterType','#filterLevel'].forEach(s=>qs(s).addEventListener(s==='#alertSearch'?'input':'change',renderRows));
    qs('#resetFilters').addEventListener('click',()=>{qs('#alertSearch').value='';qs('#filterType').value='all';qs('#filterLevel').value='all';renderRows();});
  }

  function initReview(){
    document.querySelectorAll('.decision-chip').forEach(btn=>btn.addEventListener('click',()=>{document.querySelectorAll('.decision-chip').forEach(x=>x.classList.remove('active'));btn.classList.add('active');qs('#decisionSelect').value=btn.dataset.decision;}));
    qs('#decisionSelect').addEventListener('change',e=>{document.querySelectorAll('.decision-chip').forEach(x=>x.classList.toggle('active',x.dataset.decision===e.target.value));});
    qs('#reviewForm').addEventListener('submit',async e=>{
      e.preventDefault(); const btn=e.submitter; const old=btn.textContent;
      const decisions={'Confirm alert':'confirm','Downgrade':'downgrade','Escalate':'escalate','Request data verification':'request_data_verification','Dismiss with reason':'dismiss'};
      const justification=qs('#reviewForm textarea').value.trim();
      if(justification.length<3){alert('Please provide a clear review justification.');return;}
      btn.textContent='Saving…';btn.disabled=true;
      try{const result=await window.CHF_API.reviewAlert(selected.id,{decision:decisions[qs('#decisionSelect').value],justification,reviewer:'Platform Analyst'});selected.status=result.status;selected.reviewer=result.reviewer;renderRows();renderSelected();btn.textContent='Review saved ✓';}
      catch(error){alert(`Unable to save review: ${error.message}`);btn.textContent=old;}
      finally{setTimeout(()=>{btn.textContent=old;btn.disabled=false;},1200);}
    });
  }

  document.addEventListener('DOMContentLoaded',async()=>{
    initFilters();initReview();
    try{const records=await window.CHF_API.getAlerts();alerts=records.map(fromApi);selected=alerts[0];window.CHF_API.displayApiState('Live research workflow: alert review decisions are saved to the local platform database.','warning');}
    catch(error){window.CHF_API.displayApiState(`API unavailable; showing demonstration alerts. ${error.message}`,'error');}
    renderSummary();renderRows();renderSelected();
  });
})();
