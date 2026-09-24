(() => {
  const qs=selector=>document.querySelector(selector);
  const percent=value=>value==null?'—':`${(Number(value)*100).toFixed(1)}%`;
  document.addEventListener('DOMContentLoaded',async()=>{
    try{
      const payload=await window.CHF_API.getMonitoring();
      const evaluation=payload.evaluation, study=payload.policy_study, policy=study?.policy;
      const challengers=payload.transition_challengers;
      qs('#metricRecall').textContent=percent(evaluation.recall);qs('#metricPrecision').textContent=percent(evaluation.precision);
      qs('#metricMissed').textContent=evaluation.confusion_matrix.fn;qs('#metricCoverage').textContent=`${payload.validation.forecast_rows}/${payload.validation.expected_states}`;
      qs('#monitoringStatus').textContent=policy?'Candidate policy requires shadow validation':'Retrospective evaluation available';
      qs('#readinessChip').textContent='Research only';qs('#readinessChip').className='readiness-chip blocked';
      if(policy){
        qs('#monitoringDecision').textContent=policy.decision;
        qs('#emergencePolicy').textContent=`Rank ${policy.emergence_track.model}; review the top ${policy.emergence_track.monthly_watch_budget} inactive states each month.`;
        qs('#auditRecall').textContent=percent(policy.locked_audit.emergence_recall);qs('#auditPrecision').textContent=percent(policy.locked_audit.watch_precision);qs('#auditAuc').textContent=Number(policy.locked_audit.roc_auc).toFixed(3);qs('#auditAp').textContent=Number(policy.locked_audit.average_precision).toFixed(3);
        qs('#auditInterpretation').textContent='The candidate reduces uncontrolled alert volume, but locked-month emergence discrimination remains insufficient for operational promotion.';
        qs('#auditPeriod').textContent=`Locked audit: ${study.final_audit_period}`;
        qs('#monthlyMetrics').innerHTML=study.monthly_metrics.map(row=>`<tr><td>${row.period}</td><td>${row.events}</td><td>${row.signals}</td><td>${percent(row.recall)}</td><td>${percent(row.precision)}</td><td>${row.false_negatives}</td><td>${row.false_positives}</td></tr>`).join('');
        qs('#recommendations').innerHTML=study.recommendations.map((item,index)=>`<div class="recommendation-item"><i>${index+1}</i><span>${item}</span></div>`).join('');
      }
      if(challengers){
        const summaries=challengers.summaries;
        qs('#challengerRows').innerHTML=Object.values(summaries).map(item=>{const audit=item.locked_audit;const safe=item.task==='persistence'&&item.locked_audit_baseline.recall>audit.recall;const decision=item.task==='emergence'?'Blocked: weak emergence detection':safe?'Keep active-surveillance baseline':'Shadow challenger';return `<tr><td><strong>${item.task.replace(/^./,m=>m.toUpperCase())}</strong></td><td>${item.champion}</td><td>${Number(item.threshold).toFixed(2)}</td><td>${percent(item.development.recall)}</td><td>${percent(audit.recall)}</td><td>${percent(audit.precision)}</td><td>${Number(audit.f2).toFixed(3)}</td><td>${audit.alerts}</td><td><span class="badge-soft ${decision.startsWith('Blocked')?'red':'amber'}">${decision}</span></td></tr>`;}).join('');
        qs('#challengerInterpretation').textContent=`Emergence selected ${summaries.emergence.champion} before the audit, but detected ${summaries.emergence.locked_audit.tp} of ${summaries.emergence.locked_audit.events} audit emergences. Persistence modeling did not safely outperform continued monitoring of all active states. Neither challenger has been promoted.`;
      }
      window.CHF_API.displayApiState('Research monitoring: metrics are retrospective and must not be interpreted as operational certification.','warning');
    }catch(error){window.CHF_API.displayApiState(`Monitoring evidence unavailable: ${error.message}`,'error');qs('#monitoringStatus').textContent='Unable to load monitoring evidence';}
  });
})();
