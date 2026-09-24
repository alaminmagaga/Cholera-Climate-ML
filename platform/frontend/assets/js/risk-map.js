
(() => {
  let data = window.CHF_DATA;
  const riskColors = {critical:'#ef2e2e', elevated:'#f97316', watch:'#f4ba22', low:'#22a447', unknown:'#c9d2e2'};
  const riskLabels = {critical:'Critical', elevated:'Elevated', watch:'Watch', low:'Low', unknown:'No data'};
  const zones = {
    'Sokoto':'North West','Kebbi':'North West','Zamfara':'North West','Katsina':'North West','Kano':'North West','Kaduna':'North West','Jigawa':'North West',
    'Borno':'North East','Yobe':'North East','Bauchi':'North East','Gombe':'North East','Adamawa':'North East','Taraba':'North East',
    'Niger':'North Central','Kwara':'North Central','Kogi':'North Central','Benue':'North Central','Plateau':'North Central','Nasarawa':'North Central','FCT':'North Central',
    'Lagos':'South West','Ogun':'South West','Oyo':'South West','Osun':'South West','Ondo':'South West','Ekiti':'South West',
    'Enugu':'South East','Anambra':'South East','Imo':'South East','Abia':'South East','Ebonyi':'South East',
    'Edo':'South South','Delta':'South South','Bayelsa':'South South','Rivers':'South South','Akwa Ibom':'South South','Cross River':'South South'
  };
  let stateData = {};
  function buildStateData() {
    stateData = Object.fromEntries(data.states.map(s => [s[0].toLowerCase(), {name:s[0],lat:s[1],lon:s[2],score:s[3],level:s[4],zone:s[6]||zones[s[0]]||'North Central',alertType:s[5],stateCode:s[7]}]));
  }
  buildStateData();
  const selectedSeries = {
    'Kano':[.57,.61,.60,.68,.72,.69,.78],
    'Borno':[.72,.75,.79,.81,.83,.85,.87],
    'Sokoto':[.68,.73,.75,.77,.79,.80,.82]
  };
  const primaryNames = {risk:'Forecast risk probability', activity:'Current reported activity', wash:'WASH vulnerability', population:'Population density', surface:'Surface-water indicators'};
  const overlayNames = {rainfall:'Rainfall anomaly', neighbours:'Active neighbouring states', none:'None'};
  const qs = s => document.querySelector(s);
  const qsa = s => [...document.querySelectorAll(s)];
  let map, geoLayer, bounds, selectedName='Kano', horizon=1;
  let selectedLayer=null;
  let sparkline=null;

  const layerScore = (st, layer) => {
    const x = st.score;
    if (layer === 'risk') return x;
    if (layer === 'activity') return Math.min(.99, Math.max(.05, x * .82 + ((st.name.length % 5) * .025)));
    if (layer === 'wash') return Math.min(.99, Math.max(.05, x * .72 + ((st.name.charCodeAt(0)%7)*.035)));
    if (layer === 'population') return Math.min(.99, Math.max(.05, .28 + ((st.name.length*13)%63)/100));
    if (layer === 'surface') return Math.min(.99, Math.max(.05, .18 + ((st.name.charCodeAt(st.name.length-1)%70)/100)));
    return x;
  };
  function levelFromScore(score) {
    if (score >= .70) return 'critical';
    if (score >= .50) return 'elevated';
    if (score >= .25) return 'watch';
    return 'low';
  }
  function colorFor(st) {
    const layer = qs('#primaryLayer').value;
    if (layer === 'risk') return riskColors[st.level] || riskColors.unknown;
    const score = layerScore(st, layer);
    if (layer === 'activity') {
      return score > .7 ? '#ef4444' : score > .45 ? '#f97316' : score > .25 ? '#f5c542' : '#22c55e';
    }
    const scales = {
      wash:['#e9f1ff','#c7d9ff','#8fb1ff','#4c7feb','#173e9d'],
      population:['#eff6ff','#dbeafe','#93c5fd','#3b82f6','#1d4ed8'],
      surface:['#effafc','#c7eff5','#79d5e4','#2aa8bf','#14788e']
    };
    const a = scales[layer] || scales.wash;
    return a[Math.min(4, Math.floor(score*5))];
  }
  function normalizeName(feature) {
    const raw = feature.properties?.ID || feature.properties?.CAPTION || feature.properties?.name || '';
    return raw.replace(/\s+State$/i,'').trim();
  }
  function allowed(st) {
    const zone = qs('#zoneFilter').value;
    const checked = qsa('#riskChecks input:checked').map(x=>x.value);
    return (zone === 'all' || st.zone === zone) && checked.includes(st.level);
  }
  function styleFeature(feature) {
    const name = normalizeName(feature);
    const st = stateData[name.toLowerCase()];
    if (!st) return {color:'#fff',weight:1.4,fillColor:'#d6dce8',fillOpacity:.55};
    const isAllowed = allowed(st);
    return {
      color: name === selectedName ? '#0b1f57' : '#ffffff',
      weight: name === selectedName ? 3 : 1.6,
      fillColor: colorFor(st),
      fillOpacity: isAllowed ? 1 : .12,
      lineJoin:'round',
      lineCap:'round'
    };
  }
  function updateLegend() {
    const layer = qs('#primaryLayer').value;
    const legend = qs('#mapLegend');
    if (layer === 'risk') {
      legend.innerHTML = `<h4>Risk Level</h4><div class="map-legend-line"><i style="background:#ef2e2e"></i>Critical</div><div class="map-legend-line"><i style="background:#f97316"></i>Elevated</div><div class="map-legend-line"><i style="background:#f4ba22"></i>Watch</div><div class="map-legend-line"><i style="background:#22a447"></i>Low</div>`;
    } else {
      legend.innerHTML = `<h4>${primaryNames[layer]}</h4><div class="map-legend-line"><i style="background:#dbeafe"></i>Lower</div><div class="map-legend-line"><i style="background:#93c5fd"></i>Moderate</div><div class="map-legend-line"><i style="background:#3b82f6"></i>High</div><div class="map-legend-line"><i style="background:#1d4ed8"></i>Very high</div>`;
    }
  }
  function updateMapStyles() {
    if (geoLayer) geoLayer.setStyle(styleFeature);
    updateLegend();
    qs('#primaryBadge').textContent = `Primary: ${primaryNames[qs('#primaryLayer').value]}`;
    qs('#overlayBadge').textContent = `Overlay: ${overlayNames[qs('#contextOverlay').value]}`;
    renderViewSummary();
  }
  function renderViewSummary() {
    const arr = Object.values(stateData).filter(s => s.name !== 'FCT' ? allowed(s) : true).sort((a,b)=>layerScore(b, qs('#primaryLayer').value)-layerScore(a, qs('#primaryLayer').value)).slice(0,5);
    qs('#viewSummaryBody').innerHTML = arr.map(st => {
      const score=layerScore(st, qs('#primaryLayer').value);
      const lev=qs('#primaryLayer').value==='risk'?st.level:levelFromScore(score);
      return `<tr><td>${st.name}</td><td>${score.toFixed(2)}</td><td><span class="badge-soft ${lev==='critical'?'red':lev==='elevated'?'orange':lev==='watch'?'amber':'green'}">${riskLabels[lev]}</span></td><td>${st.zone}</td></tr>`;
    }).join('');
    const zone = qs('#zoneFilter').value === 'all' ? 'All' : qs('#zoneFilter').value;
    qs('#viewSummaryText').innerHTML = `<i class="bi bi-clipboard-data"></i><span>Showing top states for ${qs('#mapMonth').value} · Horizon: ${horizon} month${horizon>1?'s':''} · Zone: ${zone} · Layer: ${primaryNames[qs('#primaryLayer').value]} · Overlay: ${overlayNames[qs('#contextOverlay').value]}.</span>`;
  }
  function stateDetails(st) {
    const change = st.score > .65 ? '+0.09' : st.score > .45 ? '+0.04' : '-0.02';
    const activity = st.score > .65 ? 'Active reported activity' : st.score > .42 ? 'Intermittent activity' : 'Low reported activity';
    const classification = st.score > .72 ? 'Persistence' : st.score > .52 ? 'Emergence watch' : 'Monitoring';
    const quality = st.score > .75 ? 'Good' : st.score > .5 ? 'Moderate' : 'Good';
    return [
      ['Forecast Probability', `<span class="big-prob">${st.score.toFixed(2)}</span>`],
      ['Alert Level', `<span class="badge-soft ${st.level==='critical'?'red':st.level==='elevated'?'orange':st.level==='watch'?'amber':'green'}">${riskLabels[st.level]}</span>`],
      ['Current Activity Status', `<span class="badge-soft green">${activity}</span>`],
      ['Classification', `<span class="badge-soft blue">${classification}</span>`],
      ['Probability Change', `<span style="color:#159a49">↑ ${change}</span> <small style="color:#7885a5">vs previous month</small>`],
      ['Principal Drivers', 'Rainfall anomaly, WASH vulnerability, active neighbouring states'],
      ['Data Quality', `<span class="badge-soft ${quality==='Good'?'green':'amber'}">${quality}</span>`]
    ];
  }
  function selectState(name, focus=true) {
    const st = stateData[name.toLowerCase()];
    if (!st) return;
    selectedName = st.name;
    qs('#selectedStateName').textContent = st.name;
    qs('#selectedStateRows').innerHTML = stateDetails(st).map(([k,v])=>`<div class="state-overview-row"><span>${k}</span><strong>${v}</strong></div>`).join('');
    if (sparkline) {
      const vals = selectedSeries[st.name] || [Math.max(.08,st.score-.2),Math.max(.1,st.score-.15),Math.max(.12,st.score-.08),Math.max(.15,st.score-.04),st.score-.02,st.score,Math.min(.99,st.score+.03)];
      sparkline.setOption({series:[{data:vals}]});
    }
    if (geoLayer) {
      geoLayer.eachLayer(l => {
        const n=normalizeName(l.feature);
        l.setStyle(styleFeature(l.feature));
        if (n===st.name) {
          selectedLayer=l;
          l.bringToFront();
          if (focus) map.fitBounds(l.getBounds(), {padding:[45,45],maxZoom:7,animate:true});
        }
      });
    }
  }
  async function initMap() {
    if (!window.L) return;
    map = L.map('riskExplorerMap',{zoomControl:true,attributionControl:false,scrollWheelZoom:false,doubleClickZoom:false,boxZoom:false,minZoom:5,maxZoom:8});
    try {
      const res = await fetch(data.boundaryUrl,{cache:'force-cache'});
      if (!res.ok) throw new Error('GeoJSON unavailable');
      const gj = await res.json();
      geoLayer = L.geoJSON(gj,{
        smoothFactor:.55,
        style:styleFeature,
        onEachFeature:(feature,layer)=>{
          const name=normalizeName(feature);
          const st=stateData[name.toLowerCase()];
          if (st) {
            const light = st.level==='watch' || st.level==='low' || qs('#primaryLayer').value!=='risk';
            layer.bindTooltip(name.toUpperCase(),{permanent:true,direction:'center',className:`risk-explorer-label ${light?'label-light':''}`,opacity:1});
            layer.on({
              mouseover:e=>{e.target.setStyle({weight:2.6,color:'#0b1f57'});e.target.bringToFront();},
              mouseout:e=>{e.target.setStyle(styleFeature(feature));},
              click:()=>selectState(name,false)
            });
          }
        }
      }).addTo(map);
      bounds=geoLayer.getBounds();
      map.fitBounds(bounds,{padding:[10,10],animate:false});
      map.setMaxBounds(bounds.pad(.03));
      qs('#mapEmpty').style.display='none';
      qs('#mapStatus').textContent='Nigeria only · State-level forecast risk · click any state';
      setTimeout(()=>map.invalidateSize(false),80);
      selectState('Kano',false);
    } catch(err) {
      qs('#riskExplorerMap').style.display='none';
      qs('#mapEmpty').textContent='Nigeria state boundary could not load. Run the project through a local web server with internet access.';
      qs('#mapStatus').textContent='Boundary source unavailable';
    }
  }
  function initSparkline(){
    if(!window.echarts)return;
    sparkline=echarts.init(qs('#stateSparkline'),null,{renderer:'canvas'});
    sparkline.setOption({
      grid:{left:2,right:2,top:6,bottom:2},
      xAxis:{type:'category',show:false,data:[1,2,3,4,5,6,7]},
      yAxis:{type:'value',show:false,min:0,max:1},
      series:[{type:'line',smooth:true,symbol:'circle',symbolSize:4,data:selectedSeries.Kano,lineStyle:{color:'#f97316',width:2},itemStyle:{color:'#f97316'},areaStyle:{color:'rgba(249,115,22,.09)'}}]
    });
    window.addEventListener('resize',()=>sparkline?.resize());
  }
  function syncRadios() {
    qsa('#primaryRadios input').forEach(r=>r.checked=r.value===qs('#primaryLayer').value);
    qsa('#overlayRadios input').forEach(r=>r.checked=r.value===qs('#contextOverlay').value);
  }
  function initControls(){
    qsa('#horizonToggle button').forEach(btn=>btn.addEventListener('click',()=>{
      qsa('#horizonToggle button').forEach(b=>b.classList.remove('active'));btn.classList.add('active');horizon=+btn.dataset.horizon;renderViewSummary();
    }));
    const list=qs('#stateOptions'); list.innerHTML=Object.values(stateData).sort((a,b)=>a.name.localeCompare(b.name)).map(s=>`<option value="${s.name}"></option>`).join('');
    qs('#stateSearch').addEventListener('change',e=>selectState(e.target.value,true));
    qs('#stateSearch').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();selectState(e.target.value,true);}});
    qsa('#riskChecks input').forEach(x=>x.addEventListener('change',updateMapStyles));
    ['zoneFilter','primaryLayer','contextOverlay','mapMonth'].forEach(id=>qs('#'+id).addEventListener('change',()=>{updateMapStyles();syncRadios();}));
    qsa('#primaryRadios input').forEach(r=>r.addEventListener('change',()=>{qs('#primaryLayer').value=r.value;updateMapStyles();}));
    qsa('#overlayRadios input').forEach(r=>r.addEventListener('change',()=>{qs('#contextOverlay').value=r.value;updateMapStyles();}));
    qs('#resetMapControls').addEventListener('click',()=>{
      qs('#zoneFilter').value='all';qs('#primaryLayer').value='risk';qs('#contextOverlay').value='rainfall';qsa('#riskChecks input').forEach(x=>x.checked=true);horizon=1;qsa('#horizonToggle button').forEach((b,i)=>b.classList.toggle('active',i===0));syncRadios();updateMapStyles();if(bounds)map.fitBounds(bounds,{padding:[10,10]});selectState('Kano',false);
    });
    qs('#exportMap').addEventListener('click',()=>alert('Export hook ready. Connect this button to server-side PNG/PDF map export or Leaflet image export.'));
    qs('#openStateProfile').addEventListener('click',()=>{window.location.href='state-profile.html';});
    qs('#viewFullRanking').addEventListener('click',()=>alert('Full ranking view can be connected to /api/v1/risk-ranking with the active filters.'));
  }
  document.addEventListener('DOMContentLoaded', async ()=>{
    try {
      const payload = await window.CHF_API.getDashboard();
      data = window.CHF_API.dashboardToLegacy(payload);
      window.CHF_DATA = data;
      buildStateData();
      window.CHF_API.displayApiState(`Research mode: showing the retrospective ${payload.metadata.target_month} forecast for all ${payload.summary.total} administrative units.`, 'warning');
      const month = document.querySelector('#mapMonth');
      if (month) month.innerHTML = `<option>${payload.metadata.target_month}</option>`;
    } catch (error) {
      window.CHF_API.displayApiState(`API unavailable; map is using demonstration data. ${error.message}`, 'error');
    }
    initSparkline();initControls();renderViewSummary();initMap();
  });
})();
