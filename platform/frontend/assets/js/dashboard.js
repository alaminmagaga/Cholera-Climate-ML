(() => {
  let data = window.CHF_DATA;
  const qs = (s) => document.querySelector(s);
  const qsa = (s) => [...document.querySelectorAll(s)];
  const riskColors = { critical:'#ef2e2e', elevated:'#f97316', watch:'#f4ba22', low:'#22a447', unknown:'#c9d2e2' };
  const prettyLevel = s => s.charAt(0).toUpperCase() + s.slice(1);

  function renderKpis() {
    const counts = data.states.reduce((a,s)=>{ a[s[4]]=(a[s[4]]||0)+1; return a; },{});
    qs('#kpiCritical').textContent = counts.critical || 0;
    qs('#kpiElevated').textContent = counts.elevated || 0;
    qs('#kpiWatch').textContent = counts.watch || 0;
    qs('#kpiLow').textContent = counts.low || 0;
    qs('#takeawayCritical').textContent = `${counts.critical || 0} states are in Critical risk.`;
    qs('#sidebarUpdated').textContent = data.meta.lastUpdated;
    qsa('.kpi-copy small').forEach(note=>note.textContent='Canonical count for this forecast run');
  }

  function renderRanking() {
    const top = [...data.states].sort((a,b)=>b[3]-a[3]).slice(0,10);
    qs('#rankingList').innerHTML = top.map((s,i)=>`
      <div class="ranking-row ${i===4?'divider-after':''}">
        <span class="ranking-index">${i+1}</span>
        <span class="ranking-state">${s[0]}</span>
        <span class="ranking-track"><span class="ranking-fill" style="display:block;width:${Math.round(s[3]*100)}%;background:${riskColors[s[4]]}"></span></span>
        <span class="ranking-value">${s[3].toFixed(2)}</span>
      </div>`).join('');
  }

  function renderAlerts() {
    qs('#alertsBody').innerHTML = data.alerts.map(a=>`
      <tr>
        <td class="alert-id">${a.id}</td><td>${a.state}</td><td>${a.type}</td><td>${a.date}</td>
        <td><span class="priority-pill ${a.level}">${a.priority}</span></td>
      </tr>`).join('');
  }

  function levelClass(level) {
    level = level.toLowerCase();
    return level.includes('critical')?'critical':level.includes('elevated')?'elevated':level.includes('watch')?'watch':'low';
  }

  function renderZones() {
    qs('#zonesBody').innerHTML = data.zones.map(z=>`
      <tr>
        <td>${z.zone}</td><td>${z.score.toFixed(2)}</td><td><span class="risk-pill ${levelClass(z.level)}">${z.level}</span></td>
        <td>${z.critical}</td><td>${z.elevated}</td><td>${z.watch}</td><td>${z.low}</td>
      </tr>`).join('');
  }

  function renderDrivers() {
    if (!data.drivers?.length) {
      qs('#driversList').innerHTML = '<div class="platform-status-banner">National driver claims are hidden until validated explanation records are available. Open a State Profile for observed indicators.</div>';
      return;
    }
    qs('#driversList').innerHTML = data.drivers.map(d=>`
      <div class="driver-row">
        <span class="driver-icon">${d.icon}</span>
        <span class="driver-name">${d.name}</span>
        <span class="driver-track"><span class="driver-fill" style="display:block;width:${d.score*100}%;background:${d.color}"></span></span>
        <span class="driver-score">${d.score.toFixed(2)}</span>
      </div>`).join('');
  }

  function renderFallbackMap() {
    const fallback = qs('#mapFallback');
    if (!fallback) return;
    fallback.innerHTML = `
      <div class="map-load-message">
        <strong>Nigeria state boundary unavailable</strong>
        <span>Start the page through a local web server with internet access so the Nigeria GeoJSON can load.</span>
      </div>`;
  }

  let leafletMap;
  let nigeriaBounds;
  async function initMap() {
    renderFallbackMap();
    if (!window.L) {
      qs('#riskMap').style.display='none';
      qs('#mapStatus').textContent='Leaflet unavailable';
      return;
    }

    // Deliberately use NO basemap tiles. The map displays Nigeria only.
    leafletMap = L.map('riskMap', {
      zoomControl:false,
      attributionControl:false,
      dragging:false,
      scrollWheelZoom:false,
      doubleClickZoom:false,
      touchZoom:false,
      boxZoom:false,
      keyboard:false,
      tap:false
    });

    const riskByState = Object.fromEntries(data.states.map(s=>[s[0].toLowerCase(), {score:s[3],level:s[4]}]));

    try {
      const res = await fetch(data.boundaryUrl, {cache:'force-cache'});
      if (!res.ok) throw new Error('boundary fetch failed');
      const gj = await res.json();

      const layer = L.geoJSON(gj, {
        smoothFactor: .6,
        style: feature => {
          const stateName=(feature.properties?.ID || feature.properties?.CAPTION || '').toLowerCase();
          const r=riskByState[stateName];
          return {
            color:'#ffffff',
            weight:1.6,
            fillColor:r ? riskColors[r.level] : riskColors.unknown,
            fillOpacity:1,
            lineCap:'round',
            lineJoin:'round'
          };
        },
        onEachFeature: (feature, stateLayer) => {
          const name=feature.properties?.ID || feature.properties?.CAPTION || 'State';
          const r=riskByState[name.toLowerCase()];
          const level=r?.level || 'unknown';

          // Permanent state labels keep the Nigeria map readable like the supplied reference.
          stateLayer.bindTooltip(name.toUpperCase(), {
            permanent:true,
            direction:'center',
            className:`state-label-tooltip state-label-${level}`,
            opacity:1
          });

          stateLayer.on({
            mouseover:e=>{
              e.target.setStyle({weight:2.5,color:'#10245c'});
              e.target.bringToFront();
            },
            mouseout:e=>{
              e.target.setStyle({weight:1.6,color:'#ffffff'});
            },
            click:()=>{
              const detail = r ? `${prettyLevel(r.level)} risk · ${r.score.toFixed(2)}` : 'No forecast record';
              L.popup({closeButton:false,offset:[0,-4]})
                .setLatLng(stateLayer.getBounds().getCenter())
                .setContent(`<strong>${name}</strong><br>${detail}`)
                .openOn(leafletMap);
            }
          });
        }
      }).addTo(leafletMap);

      nigeriaBounds = layer.getBounds();
      leafletMap.fitBounds(nigeriaBounds, {padding:[8,8], animate:false});
      leafletMap.setMaxBounds(nigeriaBounds.pad(.01));
      qsa('.map-fallback').forEach(el=>el.style.display='none');
      qs('#mapStatus').textContent='Nigeria only · State-level forecast risk';

      // Leaflet sometimes measures before responsive grid sizing is complete.
      requestAnimationFrame(()=>{
        leafletMap.invalidateSize(false);
        leafletMap.fitBounds(nigeriaBounds, {padding:[8,8], animate:false});
      });
    } catch (e) {
      qs('#riskMap').style.display='none';
      qs('#mapFallback').style.display='grid';
      qs('#mapStatus').textContent='Nigeria boundary source unavailable';
    }
  }

  function initTrendChart() {
    if (!window.echarts) {
      qs('#riskTrendChart').style.display='none';
      qs('#trendFallback').style.display='block';
      return;
    }
    const chart=echarts.init(qs('#riskTrendChart'), null, {renderer:'canvas'});
    chart.setOption({
      animationDuration: 650,
      grid:{left:38,right:15,top:16,bottom:34},
      tooltip:{trigger:'axis', backgroundColor:'#fff', borderColor:'#dfe5ee', textStyle:{color:'#14265f',fontSize:10}},
      xAxis:{type:'category',boundaryGap:false,data:data.trend.months,axisLine:{lineStyle:{color:'#dfe5ee'}},axisTick:{show:false},axisLabel:{color:'#56678f',fontSize:9}},
      yAxis:{type:'value',min:0,axisLine:{show:false},axisTick:{show:false},splitLine:{lineStyle:{color:'#eef1f5'}},axisLabel:{color:'#6c789a',fontSize:8}},
      series:[
        {name:'Critical',type:'bar',stack:'states',data:data.trend.critical,itemStyle:{color:riskColors.critical}},
        {name:'Elevated',type:'bar',stack:'states',data:data.trend.elevated,itemStyle:{color:riskColors.elevated}},
        {name:'Watch',type:'bar',stack:'states',data:data.trend.watch,itemStyle:{color:riskColors.watch}},
        {name:'Low',type:'bar',stack:'states',data:data.trend.low,itemStyle:{color:riskColors.low}}
      ]
    });
    window.addEventListener('resize',()=>chart.resize());
  }

  function initMonthSelector() {
    qs('#forecastMonth').addEventListener('change',e=>{
      const label=e.target.options[e.target.selectedIndex].text.replace(' (Forecast)','');
      qs('#forecastHeadline').textContent=`${label} Forecast`;
      qs('#kpiMonth').textContent=label;
      // API-ready hook: replace with fetch(`/api/v1/dashboard?month=${e.target.value}`)
    });
  }

  document.addEventListener('DOMContentLoaded', async ()=>{
    try {
      const payload = await window.CHF_API.getDashboard();
      data = window.CHF_API.dashboardToLegacy(payload);
      window.CHF_DATA = data;
      const target = payload.metadata.target_month;
      qs('#forecastHeadline').textContent = `${target} Retrospective Forecast`;
      qs('#kpiMonth').textContent = target;
      qs('#kpiMonthRange').textContent = `Data cutoff: ${data.meta.dataCutoff}`;
      const select = qs('#forecastMonth');
      select.innerHTML = `<option value="${target}" selected>${target} (Retrospective)</option>`;
      window.CHF_API.displayApiState(`Research mode: retrospective ${target} forecast using data through ${data.meta.dataCutoff}. Not a current public-health alert.`, 'warning');
      const footer=document.querySelector('.dashboard-footer span');
      if(footer) footer.textContent=`Canonical API data · ${data.meta.modelVersion} · cutoff ${data.meta.dataCutoff}`;
    } catch (error) {
      window.CHF_API.displayApiState(`API unavailable; showing demonstration data. ${error.message}`, 'error');
    }
    renderKpis(); renderRanking(); renderAlerts(); renderZones(); renderDrivers();
    initMonthSelector(); initTrendChart(); initMap();
  });
})();
