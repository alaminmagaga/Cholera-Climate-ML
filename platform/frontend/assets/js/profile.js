(() => {
  const boundaryUrl='https://raw.githubusercontent.com/davetaz/nigeria-map/refs/heads/gh-pages/data/processed/nigeria_regions.json';
  const qs=s=>document.querySelector(s);
  let profileStateName='Kano';

  async function initMiniMap(){
    if(!window.L) return;
    const map=L.map('profileMiniMap',{zoomControl:false,attributionControl:false,dragging:false,scrollWheelZoom:false,doubleClickZoom:false,touchZoom:false,boxZoom:false,keyboard:false});
    try{
      const res=await fetch(boundaryUrl,{cache:'force-cache'}); if(!res.ok) throw new Error();
      const gj=await res.json();
      const layer=L.geoJSON(gj,{smoothFactor:.7,style:f=>{const n=(f.properties?.ID||f.properties?.CAPTION||'').toLowerCase();const active=n===profileStateName.toLowerCase();return{color:active?'#ffffff':'rgba(255,255,255,.14)',weight:active?1.8:.65,fillColor:active?'#ffffff':'#2a69c4',fillOpacity:active?1:.55};},onEachFeature:(f,l)=>{const n=f.properties?.ID||f.properties?.CAPTION||'';if(n.toLowerCase()===profileStateName.toLowerCase())l.bindTooltip(profileStateName.toUpperCase(),{permanent:true,direction:'center',className:'profile-state-label',opacity:1});}}).addTo(map);
      const b=layer.getBounds(); map.fitBounds(b,{padding:[3,3],animate:false}); map.setMaxBounds(b.pad(.01)); qs('#profileMapFallback').style.display='none';
      requestAnimationFrame(()=>{map.invalidateSize(false);map.fitBounds(b,{padding:[3,3],animate:false});});
    }catch(e){ qs('#profileMiniMap').style.display='none'; }
  }

  function initRiskHistory(){
    if(!window.echarts) return;
    const chart=echarts.init(qs('#riskHistoryChart'));
    const months=['Jun 23','Sep 23','Dec 23','Mar 24','Jun 24','Sep 24','Dec 24','Mar 25','May 25'];
    chart.setOption({animationDuration:500,grid:{left:42,right:18,top:28,bottom:35},tooltip:{trigger:'axis'},legend:{top:0,left:0,itemWidth:16,itemHeight:2,textStyle:{fontSize:9,color:'#42537f'},data:['Forecast Risk','Observed Activity','Alert Threshold']},xAxis:{type:'category',data:months,boundaryGap:false,axisLine:{lineStyle:{color:'#dfe5ee'}},axisTick:{show:false},axisLabel:{fontSize:8,color:'#6a789d'}},yAxis:{type:'value',min:0,max:1,interval:.2,axisLine:{show:false},axisTick:{show:false},splitLine:{lineStyle:{color:'#edf1f6'}},axisLabel:{fontSize:8,color:'#6a789d'}},series:[{name:'Forecast Risk',type:'line',smooth:.25,symbol:'circle',symbolSize:5,data:[.28,.41,.46,.19,.24,.58,.55,.78,.82],lineStyle:{color:'#f97316',width:2},itemStyle:{color:'#f97316'}},{name:'Observed Activity',type:'line',smooth:.25,symbol:'circle',symbolSize:5,data:[.14,.37,.51,.29,.10,.39,.36,.56,.60],lineStyle:{color:'#1761ea',width:2},itemStyle:{color:'#1761ea'}},{name:'Alert Threshold',type:'line',symbol:'none',data:Array(months.length).fill(.55),lineStyle:{color:'#ef2e2e',width:1.5,type:'dashed'}}]});
    window.addEventListener('resize',()=>chart.resize());
  }

  function initClimate(){
    if(!window.echarts) return;
    const chart=echarts.init(qs('#climateChart'));
    chart.setOption({animationDuration:500,grid:{left:40,right:42,top:20,bottom:32},tooltip:{trigger:'axis'},legend:{top:0,left:0,itemWidth:16,itemHeight:2,textStyle:{fontSize:8,color:'#42537f'}},xAxis:{type:'category',data:['Dec 2024','Jan 2025','Feb 2025','Mar 2025','Apr 2025','May 2025'],axisLine:{lineStyle:{color:'#dfe5ee'}},axisTick:{show:false},axisLabel:{fontSize:8,color:'#6a789d'}},yAxis:[{type:'value',min:0,max:120,interval:30,axisLine:{show:false},axisTick:{show:false},splitLine:{lineStyle:{color:'#edf1f6'}},axisLabel:{fontSize:8,color:'#1761ea'}},{type:'value',min:16,max:40,interval:8,axisLine:{show:false},axisTick:{show:false},splitLine:{show:false},axisLabel:{fontSize:8,color:'#ef2e2e'}}],series:[{name:'Rainfall (mm)',type:'line',smooth:.3,symbol:'circle',symbolSize:4,data:[13,14,35,62,28,45],lineStyle:{color:'#1761ea',width:2},itemStyle:{color:'#1761ea'}},{name:'Temperature (°C)',type:'line',yAxisIndex:1,smooth:.3,symbol:'circle',symbolSize:4,data:[25,25.4,26,29.5,29,31.2],lineStyle:{color:'#ef2e2e',width:2},itemStyle:{color:'#ef2e2e'}}]});
    window.addEventListener('resize',()=>chart.resize());
  }

  function populateProfile(payload){
    const state=payload.state, meta=payload.metadata, level=state.risk_level.replace(/^./,m=>m.toUpperCase());
    profileStateName=state.state_name;
    qs('.profile-intro h2').textContent=`${profileStateName} State`;
    qs('.profile-zone').textContent=`${state.zone} Geopolitical Zone`;
    qs('.profile-month strong').textContent=meta.target_month;
    qs('.profile-intro p').textContent=`${level} retrospective forecast risk for ${profileStateName}, estimated from the versioned ${meta.model_name} model run.`;
    qs('.profile-takeaway p').innerHTML=`${profileStateName} is at <strong>${level} risk</strong> for ${meta.target_month}. This research output requires analyst review and is not a current public-health alert.`;
    const values=document.querySelectorAll('.profile-kpis .metric-value');
    values[0].textContent=state.current_activity?'Reported activity present':'No reported activity flag';
    values[1].textContent=`${level} Risk`; values[2].textContent=state.probability.toFixed(3); values[3].textContent=state.risk_level==='critical'?'High':state.risk_level==='elevated'?'Medium':'Watch';
    const panelByHeading=heading=>[...document.querySelectorAll('.page-panel')].find(panel=>panel.querySelector('h3')?.textContent.trim()===heading);
    ['24-Month Risk History','State Snapshot','Neighbouring-State Activity','Recent Alerts'].forEach(heading=>{const panel=panelByHeading(heading);if(panel)panel.style.display='none';});
    const dynamicPanel=panelByHeading('Dynamic Drivers (Short-Term)');
    if(dynamicPanel)dynamicPanel.querySelector('.driver-list').innerHTML=payload.dynamic_signals.map(item=>`<div class="driver-item"><div class="driver-left">${item.name}</div><strong>${item.value==null?'Not available':String(item.value)}</strong></div>`).join('');
    const structuralPanel=panelByHeading('Structural Vulnerability (Long-Term)');
    if(structuralPanel)structuralPanel.querySelector('.data-pairs').innerHTML=payload.structural_indicators.map(item=>`<div class="data-pair"><span>${item.name}</span><strong>${item.value==null?'Not available':Number(item.value).toLocaleString(undefined,{maximumFractionDigits:1})}</strong></div>`).join('');
    const climatePanel=panelByHeading('Rainfall & Temperature Trends');
    if(climatePanel){const rainfall=state.indicators.rainfall_anomaly,temp=state.indicators.temp_mean;climatePanel.querySelector('.d-flex').innerHTML=`<div><span class="micro-copy">Current rainfall anomaly</span><div class="fw-bold">${rainfall==null?'Not available':Number(rainfall).toFixed(2)}</div></div><div><span class="micro-copy">Current mean temperature</span><div class="fw-bold">${temp==null?'Not available':Number(temp).toFixed(1)+'°C'}</div></div>`;qs('#climateChart').style.display='none';climatePanel.querySelector('p.micro-copy').textContent='Current model-input indicators; a validated time series is not available in this forecast contract.';}
    window.CHF_API.displayApiState(`Research mode: ${meta.target_month} retrospective profile using data through ${new Date(meta.data_cutoff).toLocaleDateString()}.`,'warning');
  }

  document.addEventListener('DOMContentLoaded',async()=>{
    const code=new URLSearchParams(location.search).get('state')||'KAN';
    try{populateProfile(await window.CHF_API.getStateProfile(code));}
    catch(error){window.CHF_API.displayApiState(`API unavailable; showing the demonstration Kano profile. ${error.message}`,'error');}
    initMiniMap();initRiskHistory();initClimate();
  });
})();
