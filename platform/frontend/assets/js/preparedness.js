
(() => {
  const qs = s => document.querySelector(s);
  const qsa = s => [...document.querySelectorAll(s)];
  let actions = [
    {state:'Borno',alert:'ALERT-2025-1782',alertType:'Cholera Emergence',intervention:'Activate rapid response team',priority:'High',status:'Awaiting Approval',due:'May 24, 2025',stakeholder:'State Epidemiology Team',justification:'Critical forecast probability with recent case increase and active transmission signals.',evidence:'Surveillance bulletin + model forecast',notes:'Deploy within 48 hours and coordinate LGA rapid response teams.'},
    {state:'Sokoto',alert:'ALERT-2025-1781',alertType:'WASH Infrastructure Gap',intervention:'Pre-position ORS and treatment supplies',priority:'High',status:'Awaiting Approval',due:'May 28, 2025',stakeholder:'Primary Health Care Board',justification:'Elevated risk due to WASH infrastructure gap in 3 LGAs and rising cases in neighbouring states.',evidence:'Forecast + WASH assessment',notes:'Maintain adequate stock for 4 weeks based on projected caseload.'},
    {state:'Kano',alert:'ALERT-2025-1779',alertType:'Water Contamination',intervention:'Inspect water sources',priority:'Medium',status:'Approved',due:'May 22, 2025',stakeholder:'WASH Unit',justification:'Water contamination signal overlaps with areas of active transmission.',evidence:'Water quality report',notes:'Prioritize high-density LGAs and document sample results.'},
    {state:'Kaduna',alert:'ALERT-2025-1778',alertType:'Risk Communication',intervention:'Conduct community risk communication',priority:'Medium',status:'In Progress',due:'May 25, 2025',stakeholder:'Risk Communication Team',justification:'Watch-to-elevated transition and gaps in community awareness.',evidence:'Forecast brief + communication plan',notes:'Use local-language channels and high-risk ward targeting.'},
    {state:'Rivers',alert:'ALERT-2025-1776',alertType:'Case Detection',intervention:'Intensify case finding',priority:'Low',status:'Approved',due:'May 24, 2025',stakeholder:'Surveillance Unit',justification:'Recent cases detected despite lower structural vulnerability.',evidence:'Line-list review',notes:'Increase active case search in affected settlements.'},
    {state:'Bauchi',alert:'ALERT-2025-1775',alertType:'Surveillance Quality',intervention:'Verify surveillance data',priority:'Medium',status:'In Progress',due:'May 23, 2025',stakeholder:'State Epidemiology Team',justification:'Missingness in recent surveillance inputs may affect forecast confidence.',evidence:'Data-quality report',notes:'Resolve late facility reports before next model run.'},
    {state:'Oyo',alert:'ALERT-2025-1773',alertType:'Supply Readiness',intervention:'Pre-position ORS and treatment supplies',priority:'Low',status:'Approved',due:'May 26, 2025',stakeholder:'Primary Health Care Board',justification:'Seasonal risk increase and population mobility around high-density areas.',evidence:'Seasonal preparedness plan',notes:'Stock verification completed.'},
    {state:'Kebbi',alert:'ALERT-2025-1770',alertType:'Cross-border Risk',intervention:'Coordinate with neighbouring states',priority:'Medium',status:'Awaiting Approval',due:'May 27, 2025',stakeholder:'RCCE / Border Coordination',justification:'Cross-border movement and elevated risk in adjacent high-burden states.',evidence:'Mobility note + forecast map',notes:'Coordinate surveillance thresholds and referral routes.'}
  ];
  let selected = actions[1];
  const formatDate=value=>value?new Date(value).toLocaleDateString():'—';
  const fromApi=a=>({id:a.action_id,state:a.state_name,alert:a.alert_id,alertType:a.alert_type,intervention:a.intervention,priority:a.priority,status:a.status,due:formatDate(a.due_date),stakeholder:a.responsible_stakeholder,justification:'Recommendation generated from the linked forecast and alert.',evidence:'Versioned forecast and alert record',notes:a.notes||'No additional notes.'});
  function renderSummary(){
    const counts=actions.reduce((result,item)=>{result[item.status]=(result[item.status]||0)+1;return result;},{});
    const cards=document.querySelectorAll('.prep-kpis .compact-kpi');
    const values=[actions.length,counts['Awaiting Approval']||0,counts.Approved||0,counts['In Progress']||0,0];
    cards.forEach((card,index)=>{card.querySelector('strong').textContent=values[index];card.querySelector('small').textContent=index===0?`Across ${new Set(actions.map(item=>item.state)).size} states`:'Canonical workflow count';});
  }
  let chart;

  const badge = (value) => {
    const cls = value === 'High' ? 'red' : value === 'Medium' ? 'amber' : value === 'Low' ? 'green' :
      value === 'Awaiting Approval' ? 'amber' : value === 'Approved' ? 'green' : 'blue';
    return `<span class="badge-soft ${cls}">${value}</span>`;
  };
  function filtered(){
    const state=qs('#prepState').value, priority=qs('#prepPriority').value, status=qs('#prepStatus').value, term=qs('#prepSearch').value.toLowerCase().trim();
    return actions.filter(a => (state==='all'||a.state===state) && (priority==='all'||a.priority===priority) && (status==='all'||a.status===status) && (!term || `${a.state} ${a.alert} ${a.intervention} ${a.alertType}`.toLowerCase().includes(term)));
  }
  function renderRows(){
    const rows=filtered();
    qs('#prepRows').innerHTML = rows.map(a => `<tr data-id="${a.alert}" class="${a.alert===selected.alert?'selected':''}">
      <td>${a.state}</td><td>${a.alert}</td><td>${a.intervention}</td><td>${badge(a.priority)}</td><td>${badge(a.status)}</td><td>${a.due}</td></tr>`).join('') || `<tr><td colspan="6" class="text-center py-4">No actions match the active filters.</td></tr>`;
    qs('#prepCountLabel').textContent=`(${rows.length})`;
    qs('#prepPagination').textContent=`Showing ${rows.length ? 1 : 0} to ${rows.length} of ${rows.length} actions`;
    qsa('#prepRows tr[data-id]').forEach(tr=>tr.addEventListener('click',()=>{
      selected=actions.find(a=>a.alert===tr.dataset.id); renderRows(); renderSelected();
    }));
  }
  function renderSelected(){
    qs('#selectedActionState').textContent = `${selected.state} · ${selected.alert}`;
    qs('#selectedActionStatus').className = `badge-soft ${selected.status==='Awaiting Approval'?'amber':selected.status==='Approved'?'green':'blue'}`;
    qs('#selectedActionStatus').textContent = selected.status;
    const details = [
      ['State',selected.state],['Related alert',`${selected.alert} (${selected.alertType})`],['Intervention',selected.intervention],['Priority',badge(selected.priority)],
      ['Responsible stakeholder',selected.stakeholder],['Due date',selected.due],['Evidence',selected.evidence],['Notes',selected.notes]
    ];
    qs('#selectedActionDetails').innerHTML = details.map(([k,v])=>`<div class="action-detail"><span>${k}</span><strong>${v}</strong></div>`).join('');
    qs('#authorizationBox').innerHTML = selected.status==='Awaiting Approval'
      ? `<strong>Authorization status:</strong> Pending approval from an authorized health official. The recommendation cannot move to implementation until approved.`
      : `<strong>Authorization status:</strong> ${selected.status}. Review history and evidence remain available in the audit trail.`;
  }
  function initChart(){
    if(!window.echarts) return;
    chart=echarts.init(qs('#stakeholderChart'));
    chart.setOption({
      grid:{left:132,right:38,top:15,bottom:28},
      tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},
      xAxis:{type:'value',max:100,axisLabel:{formatter:'{value}%',fontSize:8,color:'#6b789a'},splitLine:{lineStyle:{color:'#eef1f5'}}},
      yAxis:{type:'category',inverse:true,data:['State Epidemiology Team','Primary Health Care Board','WASH Unit','Laboratory Services','Risk Communication Team','Rapid Response Team'],axisLabel:{fontSize:8,color:'#314675'}},
      series:[{type:'bar',barWidth:8,data:[75,60,50,40,70,45],itemStyle:{borderRadius:[0,6,6,0],color:p=>p.value>=60?'#19a04c':p.value>=50?'#f3b51c':'#f97316'},label:{show:true,position:'right',formatter:'{c}%',fontSize:8,color:'#58688f'}}]
    });
    window.addEventListener('resize',()=>chart.resize());
  }
  function init(){
    ['prepState','prepPriority','prepStatus'].forEach(id=>qs('#'+id).addEventListener('change',renderRows));
    qs('#prepSearch').addEventListener('input',renderRows);
    qs('#resetPrepFilters').addEventListener('click',()=>{qs('#prepState').value='all';qs('#prepPriority').value='all';qs('#prepStatus').value='all';qs('#prepSearch').value='';renderRows();});
    qs('#approveAction').addEventListener('click',async()=>{
      try{await window.CHF_API.updateAction(selected.id,{status:'Approved',actor:'Platform Analyst',note:'Approved through the preparedness review interface.'});selected.status='Approved';renderRows();renderSelected();}
      catch(error){alert(`Unable to approve action: ${error.message}`);}
    });
    qs('#requestRevision').addEventListener('click',async()=>{try{await window.CHF_API.updateAction(selected.id,{status:'Revision Requested',actor:'Platform Analyst',note:'Revision requested from the review interface.'});selected.status='Revision Requested';renderRows();renderSelected();}catch(error){alert(`Unable to request revision: ${error.message}`);}});
    qs('#assignStakeholder').addEventListener('click',()=>alert('Stakeholder assignment hook ready: connect this to the user/organization directory and action-assignment API.'));
    qs('#openAlert').addEventListener('click',()=>{window.location.href='alerts.html';});
    qs('#exportPrepQueue').addEventListener('click',()=>alert('CSV export hook ready for the filtered preparedness queue.'));
    renderSummary();renderRows();renderSelected();initChart();
  }
  document.addEventListener('DOMContentLoaded',async()=>{
    try{const records=await window.CHF_API.getActions();actions=records.map(fromApi);selected=actions[0];window.CHF_API.displayApiState('Live research workflow: authorization changes are persisted and audit logged.','warning');}
    catch(error){window.CHF_API.displayApiState(`API unavailable; showing demonstration actions. ${error.message}`,'error');}
    init();
  });
})();
