const escape = value => String(value ?? '').replace(/[&<>"']/g, character => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[character]));
const number = value => Number(value).toLocaleString('en-US', { maximumFractionDigits: 2 });

export const score = value => `${(Number(value) * 100).toFixed(2)}/100`;
export const points = value => `${value < 0 ? '−' : '+'}${Math.abs(value * 100).toFixed(2)}`;
export const featureNames = {
  is_transfer: 'Transaction type', amount: 'Transaction amount', oldbalanceOrg: 'Sender balance before',
  newbalanceOrig: 'Sender balance after', oldbalanceDest: 'Recipient balance before',
  newbalanceDest: 'Recipient balance after', errorBalanceOrig: 'Sender balance discrepancy',
  errorBalanceDest: 'Recipient balance discrepancy', hour: 'Hour in the simulation',
};

export function caseSelector(cases, activeKey) {
  return `<div class="case-options" aria-label="Choose a real example">${cases.map(item => {
    const transaction = item.transaction;
    return `<button class="case-option ${item.key === activeKey ? 'selected' : ''}" data-case="${escape(item.key)}"
      aria-pressed="${item.key === activeKey}" ${transaction ? '' : 'disabled'}>
      <span class="case-name">${escape(item.title)}</span>
      <strong>${transaction ? score(transaction.probability) : 'No matching case'}</strong>
      <span>${transaction ? `#${transaction.txn_id} · ${escape(transaction.decision)}` : 'None within the applied filters and threshold.'}</span>
    </button>`;
  }).join('')}</div>`;
}

function reasonList(contributions, direction) {
  const rows = contributions.filter(row => direction * row.impact > 1e-8).slice(0, 2);
  if (!rows.length) return '<p class="muted">No meaningful contribution in this direction for this case.</p>';
  return `<ul class="reason-list">${rows.map(row => `<li>
    <strong>${escape(row.label)}</strong><span>${escape(row.observation)}</span>
    <b class="${direction > 0 ? 'toward-fraud' : 'toward-legitimate'}">${points(row.impact)} score points</b>
  </li>`).join('')}</ul>`;
}

export function explanationCard(data, scale = .5) {
  const assessment = data.assessment;
  const wrong = assessment.outcome === 'False alarm' || assessment.outcome === 'Missed fraud';
  const axisLimit = Math.max(scale, ...data.contributions.map(row => Math.abs(row.impact)), .01);
  const actualLabel = data.actual ? 'Fraud' : 'Legitimate';
  return `<article class="explanation-card" aria-label="Explanation for transaction ${data.txn_id}">
    <div class="eyebrow">${escape(data.model_label)} · TRANSACTION #${data.txn_id}</div>
    <h2>${escape(assessment.decision)}</h2>
    <p class="case-facts">${data.type === 'TRANSFER' ? 'Account transfer' : 'Cash withdrawal'} ·
      ${number(data.amount)} simulated units · simulation hour ${data.step}</p>
    <div class="decision-score ${assessment.flagged ? 'flagged' : ''}">
      <div><strong>${score(data.recorded_score)}</strong><span>Model score</span></div>
      <div><strong>${score(assessment.threshold)}</strong><span>Review threshold</span></div>
    </div>
    <p>${escape(assessment.reason)}</p>
    <div class="signal-note"><strong>${escape(assessment.signal)}</strong><p>${escape(assessment.uncertainty)}</p></div>
    <p class="known-outcome ${wrong ? 'incorrect' : ''}"><strong>Known dataset label: ${actualLabel}.</strong>
      ${escape(assessment.outcome)}. This label comes from the simulation; it is separate from the model’s decision.</p>

    <div class="reason-columns">
      <section><h3>What pushed toward fraud</h3>${reasonList(data.contributions, 1)}</section>
      <section><h3>What pushed toward legitimate</h3>${reasonList(data.contributions, -1)}</section>
    </div>

    <h3>How SHAP builds this score</h3>
    <p class="explanation-help">Start at the model’s reference score, then add the signed feature contributions.
      A contribution of +10 means 10 score points toward fraud, not 10 units of money.</p>
    <div class="score-equation" aria-label="SHAP reference plus contributions equals the model output">
      <span><b>${(data.base * 100).toFixed(2)}</b>Reference</span><span>+</span>
      <span class="toward-fraud"><b>${(data.positive_total * 100).toFixed(2)}</b>Toward fraud</span><span>−</span>
      <span class="toward-legitimate"><b>${Math.abs(data.negative_total * 100).toFixed(2)}</b>Toward legitimate</span><span>=</span>
      <span><b>${(data.probability * 100).toFixed(2)}</b>Model output</span>
    </div>
    <p class="explanation-help">The reference is the model’s SHAP baseline, not the overall fraud rate.
      Contributions can share credit when features are related. Displayed values are rounded.</p>
    <div class="contribution-legend"><span class="toward-legitimate">← Toward legitimate</span><span class="toward-fraud">Toward fraud →</span></div>
    <div class="shap-scale"><span>−${number(axisLimit * 100)} points</span><span>0</span><span>+${number(axisLimit * 100)} points</span></div>
    <div class="shap-bars">${data.contributions.map(row => {
      const width = Math.abs(row.impact) / axisLimit * 49;
      return `<div class="shap-row">
        <div><strong>${escape(row.label)}</strong><small>${escape(row.display_value)}</small></div>
        <div class="shap-axis" aria-hidden="true"><div class="shap-impact ${row.impact < 0 ? 'negative' : ''}"
          style="width:${width}%;left:${row.impact < 0 ? 50 - width : 50}%"></div></div>
        <b class="${row.impact < 0 ? 'toward-legitimate' : 'toward-fraud'}">${points(row.impact)}<small>points</small></b>
      </div>`;
    }).join('')}</div>
    <details class="explanation-details"><summary>Recorded inputs and verification</summary>
      <p>The backend checked that all nine contributions plus the reference reproduce the model output,
        and that this model matches the archived transaction score within its storage tolerance.</p>
      <div class="table-wrap"><table><thead><tr><th>Recorded input</th><th>Value</th><th>Meaning</th></tr></thead><tbody>
        ${data.contributions.map(row => `<tr><td>${escape(row.label)}<code>${escape(row.feature)}</code></td>
          <td>${escape(row.display_value)}</td><td>${escape(row.description)}</td></tr>`).join('')}
      </tbody></table></div>
      <p>${escape(data.note)} Changing the review threshold changes the flag, not this model’s SHAP contributions.</p>
    </details>
  </article>`;
}

export function dataGuide() {
  return `<details class="data-guide"><summary>New to this project? Read the data and terms</summary>
    <div class="guide-grid">
      <div><h3>What is PaySim?</h3><p>A simulated mobile-money dataset. Transactions are synthetic, not live customer activity.
        Amounts have no identified currency: we call them simulated units. A step is one simulated hour.</p></div>
      <div><h3>Which data am I seeing?</h3><p>The overview covers 6,362,620 transactions across five transaction types.
        Model explanations and performance use 818,514 later test transactions, never used to train the model,
        covering account transfers and cash withdrawals. Type and time filters apply to each view’s own scope.</p></div>
      <div><h3>What does the score mean?</h3><p>A score out of 100 expresses the model’s support for fraud.
        At or above the selected threshold, a transaction is flagged for review.
        A score of 90/100 is not a verified 90% chance of fraud. A flag can be wrong.</p></div>
      <div><h3>How is success measured?</h3><p>Precision: the share of flagged transactions that really are labelled fraud.
        Recall: the share of all labelled fraud that was caught. A false alarm flags legitimate activity;
        missed fraud is fraudulent activity left unflagged. “Known label” means the simulation’s recorded outcome.</p></div>
    </div>
  </details>`;
}
