/* Public research display only. Never fabricates new signals or calls a broker. */
(function () {
  'use strict';
  const app = document.getElementById('cn-selection');
  if (!app) return;
  const data = window.CN_SELECTION_DATA;
  if (!data || !window.CN_SELECTION_VIEW || data.schema_version !== 1 || data.cards.length !== 5) {
    app.textContent = '研究记录暂不可用，请稍后刷新。没有发布新的交易信号。';
    app.setAttribute('role', 'alert');
    return;
  }
  const root = app.dataset.siteRoot || '../';
  const asset = app.dataset.assetRoot || (root + 'selection/');
  const esc = x => String(x == null ? '' : x).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const num = (x, n=2) => x == null || !Number.isFinite(Number(x)) ? '—' : Number(x).toFixed(n);
  const pct = x => num(x) + (x == null ? '' : '%');
  const signed = x => (x > 0 ? '+' : '') + pct(x);
  const tone = x => x == null ? 'cn-muted' : x > 0 ? 'cn-good' : x < 0 ? 'cn-bad' : 'cn-muted';
  const icon = name => `<i data-lucide="${name}" aria-hidden="true"></i>`;
  const pf = m => m.no_losses ? '无亏损样本' : num(m.profit_factor);
  const cardMap = Object.fromEntries(data.cards.map(c => [c.key, c]));
  const tracked = data.tracking?.products || {};
  const labels={pending:'待开盘',rejected:'未通过开盘条件',late:'补算不计',unverified:'待核实',open:'持有中',delayed:'延迟退出',settled:'已结算',
    opening_gap_outside_contract:'开幅越界',opening_limit:'开盘贴板',opening_below_support:'未高于支撑',suspended:'停牌',missing_entry_bar:'缺开盘行情',missing_exit_bar:'缺退出行情',price_basis_changed:'价格口径变化',
    control:'仅对照',busy:'账户占用',overlap:'重复持仓',cash:'资金不足',funded:'模拟纳入'};
  const stateText=r=>[labels[r.status],labels[r.reason],r.account_status!==r.status&&labels[r.account_status]].filter(Boolean).join(' · ');
  const cohort=r=>r.group==='only_v1'?'仅 1.0':r.group==='both'?'1.0 + 2.0':'2.0';
  const fraction=(yes,n)=>n?`${yes}/${n} · ${pct(100*yes/n)}`:'待结算';
  // Annotate only display copies. The signed nomination is never a settlement record.
  for(const [key,t] of Object.entries(tracked)){
    const rows=new Map(t.rows.map(x=>[x.date+x.ts_code+x.edition,x]));
    for(const r of cardMap[key].candidates){
      const result=rows.get(r.date+r.ts_code+r.edition);
      if(result)Object.assign(r,{account_status:stateText(result),pnl_pct:result.pnl_pct,entry_date:result.entry_date,
        exit_date:result.exit_date,target_hit:result.target_hit,allocation_pct:result.account_status==='funded'?t.account.size_pct:null});
    }
  }
  function trackingSection(key){
    const products=Object.entries(tracked).filter(([k])=>!key||key===k);
    if(!products.length)return '';
    const metrics=products.map(([k,t])=>{
      const s=t.summary,a=t.account;
      const book=a.state==='incomplete'?'暂不完整':a.return_pct==null?'等待纳入':signed(a.return_pct);
      return `<tr><td><a href="#${k}">${esc(cardMap[k].name)}</a><small>${esc(t.edition)} · D+${t.target_day} ≥ ${t.target_pct}%</small></td>
        <td>${s.passed} / ${s.nominated}<small>补算 ${s.late} · 待核 ${s.unverified}</small></td>
        <td>${s.eligible}<small>拒绝 ${s.rejected} · 等待 ${s.pending}</small></td>
        <td>${fraction(s.target_hits,s.target_total)}</td><td>${fraction(s.wins,s.settled)}<small>单笔均值 ${signed(s.mean_pct)}</small></td>
        <td>${book}<small>每笔 ${a.size_pct}% · 持有 ${a.open} · 跳过 ${a.skipped}</small></td>
        <td>${t.research.return_pct==null||t.research.state==='incomplete'?'待核算':signed(t.research.return_pct)}</td></tr>`;
    }).join('');
    const rows=products.flatMap(([k,t])=>t.rows.map(r=>({...r,key:k}))).sort((a,b)=>b.date.localeCompare(a.date));
    const groups=products.find(([k])=>k==='first_open')?.[1]?.groups;
    return `<section class="cn-section cn-tracking">
      <div class="cn-chart-head"><h2>2.0 机会追踪</h2><span>${esc(data.tracking.edition_start)} 至 ${esc(data.tracking.as_of)}</span></div>
      <p class="cn-muted">公开留存名单 · 日线模拟，非真实成交。达标看规定期限内净收益，盈利看已结算净收益为正。未到期不记失败。</p>
      <div class="cn-table-wrap"><table><thead><tr><th>策略与目标</th><th>新版 / 按时提名</th><th>符合开盘条件</th><th>按期达标</th><th>盈利胜率</th><th>受限账户收益</th><th>固定初始 10%</th></tr></thead><tbody>${metrics}</tbody></table></div>
      ${groups?`<p class="cn-muted">首开对照 · 两组均按 2.0 执行条件模拟，只有双通过计入新版账户。</p>
        ${['both','only_v1'].map(g=>{const x=groups[g];return `<span class="cn-pair">${g==='both'?'共同通过':'仅 1.0'}　提名 ${x.nominated} · 可买 ${x.eligible} · 达标 ${fraction(x.target_hits,x.target_total)}</span>`}).join('')}`:''}
      <div class="cn-toolbar"><label>逐笔记录 <select data-tracking-filter><option value="">全部</option><option value="only_v1">仅 1.0</option><option value="both">双版本通过</option><option value="rejected">开盘拒绝</option><option value="settled">已结算</option><option value="miss">仅旧版达标</option><option value="avoid">仅旧版亏损</option><option value="unverified">待核实</option></select></label>
      <input type="search" data-tracking-query placeholder="股票名称或代码" aria-label="追踪股票名称或代码"></div>
      <div class="cn-table-wrap"><table><thead><tr><th>信号日</th><th>股票</th><th>策略 / 版本</th><th>核算状态</th><th>买入 / 退出</th><th>净收益</th><th>按期达标</th></tr></thead>
      <tbody>${rows.map(r=>`<tr data-tstate="${r.status} ${r.group} ${r.group==='only_v1'?(r.target_hit?'miss':r.pnl_pct<0?'avoid':''):''}" data-tname="${esc(r.ts_code+r.name)}">
        <td>${r.date}</td><td><a href="${esc(stockLink(r,r.key))}">${esc(r.name)} ${esc(r.ts_code.slice(0,6))}</a></td>
        <td>${esc(cardMap[r.key].name)} · ${cohort(r)}</td><td>${esc(stateText(r))}</td>
        <td>${esc(r.entry_date||'待定')} / ${esc(r.exit_date||'待定')}</td>
        <td class="${tone(r.pnl_pct)}">${signed(r.pnl_pct)}</td><td>${r.target_hit==null?'待定':r.target_hit?'达标':'未达标'}</td></tr>`).join('')}</tbody></table></div>
      <p class="cn-muted" data-tracking-empty ${rows.length?'hidden':''}>暂无匹配的留存机会</p></section>`;
  }
  app.addEventListener('input',e=>{
    const el=e.target.closest('.cn-tracking');
    if(!el)return;
    const f=el.querySelector('[data-tracking-filter]').value;
    const q=el.querySelector('[data-tracking-query]').value.trim().toLowerCase();
    let n=0;
    el.querySelectorAll('[data-tstate]').forEach(r=>{
      r.hidden=(!!f&&!r.dataset.tstate.split(' ').includes(f))||!r.dataset.tname.toLowerCase().includes(q);
      if(!r.hidden)n++;
    });
    el.querySelector('[data-tracking-empty]').hidden=!!n;
  });
  const originalView = window.CN_SELECTION_VIEW;
  const view = {...originalView, scoreDisplay(row,key) {
    const result=originalView.scoreDisplay(row,key), label=cardMap[key]?.score_label;
    if(!label)return result;
    const raw=row.score==null?'':Number(row.score).toFixed(4);
    return {...result,detail:result.detail.endsWith('原分 · 非胜率')?label+' · 非胜率':result.detail,
      tooltip:`${label} ${raw}；不是盈利概率，不跨产品比较。`};
  }};
  window.CN_SELECTION_VIEW = view;
  const stockLink = (r,product,back) => root+r.market+'/stock/'+encodeURIComponent(r.ts_code.slice(0,6))+'.html?'+new URLSearchParams({signal:r.date,version:r.edition||"",product:product||data.cards.find(c=>c.candidates.includes(r))?.key||active,return:back||location.hash}).toString();
  const evidenceButton = r => r.edition ? `<a class="cn-icon" title="个股研究与辅助证据" aria-label="${esc(r.name)}个股研究" href="${esc(root+'analyzer/search.html?'+new URLSearchParams({q:r.ts_code.slice(0,6),signal:r.date,version:r.edition,product:data.cards.find(c=>c.candidates.includes(r)||c.current_signals.includes(r))?.key||''}))}">${icon('notebook-text')}</a>` : window.CN_CONTEXT_DATA?.stocks?.[r.ts_code] ? `<button class="cn-icon cn-evidence-open" data-evidence="${esc(r.ts_code)}" title="${esc(r.name||r.ts_code)}公司与市场证据" aria-label="${esc(r.ts_code)}公司与市场证据">${icon('notebook-text')}</button>` : '';
  function abcPoints(row) {
    const e=row.evidence||{}, points=['a','b','c','x','e','f'];
    if(!points.some(p=>e[p+'_date']))return '';
    const date=value=>/^\d{8}$/.test(String(value||''))?String(value).replace(/^(\d{4})(\d{2})(\d{2})$/,'$1-$2-$3'):'—';
    return `<details class="cn-abc-points" style="white-space:normal;min-width:210px;max-width:280px"><summary>ABC / XEF 点位</summary>${points.map(p=>`<small><strong>${p.toUpperCase()}</strong> ${date(e[p+'_date'])} · 价格 ${num(e[p+'_price'],3)}<br>确认 ${date(e[p+'_known'])}</small>`).join('')}<small>宏观冻结 ${date(e.macro_frozen_date)} · 回看 ${num(e.macro_lookback,0)} 日</small></details>`;
  }
  let currentView = view.route(location.hash, Object.keys(cardMap));
  let active = cardMap[currentView] ? currentView : 'second';
  let monitor = currentView === 'monitor';
  let market = view.routeMarket(location.hash,app.dataset.market||'all');
  let resizeTimer;
  const periods = [['2y','2年'],['1y','1年'],['6m','半年'],['3m','三个月']];

  function status(c) {
    if(c.activation_pending)return '<span class="cn-status cn-muted">待首次收盘筛选</span>';
    if(c.daily_run) {
      const r=c.daily_run;
      const label=r.state==='blocked'?view.runLabel(r):r.date!==data.expected_session?'等待最新行情':r.timely?'日更正常':'补生成记录';
      return `<span class="cn-status ${r.state==='ready'&&r.timely&&r.date===data.expected_session?'cn-good':'cn-warn'}" title="每日筛选状态；历史回测截至日另列">${label}</span>`;
    }
    return `<span class="cn-status cn-${esc(c.health.tone)}">${esc(c.health.status)}</span>`;
  }
  function kpis(m) {
    return `<div class="cn-kpis">${[
      ['账户累计收益',signed(m.return_pct),tone(m.return_pct)],
      ['净盈利胜率',pct(m.win_rate),''],['PF',pf(m),''],
      ['账户最大回撤',pct(m.drawdown_pct),'cn-bad'],['已结算交易',String(m.trades),'']
    ].map(([label,value,cls]) => `<div class="cn-kpi"><label>${label}</label><strong class="${cls}">${value}</strong></div>`).join('')}</div>`;
  }
  function reviewNotice(c) {
    const text=view.reviewText(c);
    return text?`<p class="cn-notice cn-model-review">${esc(text)}</p>`:'';
  }
  function forwardSection(c) {
    const f=c.forward;
    if(!f)return '';
    if(!f.account)return `<section class="cn-section"><h2>留存名单后续表现</h2><p class="cn-muted">${esc(f.evidence)}。当前版本暂无可核算的盘前留存股票名单。</p></section>`;
    const a=f.account, p=f.opportunities;
    return `<section class="cn-section cn-forward"><h2>${c.edition?"原版 · ":""}留存名单后续表现</h2><p class="cn-muted">${esc(f.evidence)}。名单起于 ${esc(f.start)}，行情截至 ${esc(f.asof)}，账户截至 ${esc(f.account_asof)}。</p>
      <div class="cn-table-wrap"><table><thead><tr><th>核算集合</th><th class="cn-num">已结算</th><th class="cn-num">盈利胜率</th><th class="cn-num">PF</th><th class="cn-num">账户收益</th><th class="cn-num">回撤</th></tr></thead><tbody>
      <tr><td>全部留存机会</td><td class="cn-num">${p.trades}</td><td class="cn-num">${pct(p.win_rate)}</td><td class="cn-num">${pf(p)}</td><td colspan="2">重叠机会，不计算累计收益</td></tr>
      <tr><td>每票${num(c.allocation_pct,0)}%资金账户</td><td class="cn-num">${a.trades}</td><td class="cn-num">${pct(a.win_rate)}</td><td class="cn-num">${pf(a)}</td><td class="cn-num ${tone(a.return_pct)}">${signed(a.return_pct)}</td><td class="cn-num cn-bad">${pct(a.drawdown_pct)}</td></tr></tbody></table></div>
      <p class="cn-muted">留存 ${f.observations} 条 · 待入场 ${f.pending} 条 · 证据缺失 ${f.unknown} 条。${a.trades<20?'样本不足20笔，不能据此认证胜率或实盘能力。':''}${f.legacy_risk_snapshots?' 部分旧名单的ATR来自原特征快照，其哈希在本次结算时补核。':''}${a.stale_marks?' 存在缺失盯市报价，账户收益需谨慎解读。':''}${f.state==='entry_evidence_missing'?' 入场证据缺失，账户时钟已停止，未按空仓继续计算。':''}</p>
      ${f.state==='exit_evidence_missing'?'<p class="cn-notice">持仓退出或盯市证据缺失，账户停在最后可核算日期；没有假定卖出，也没有把未知资金继续用于买入。</p>':''}
      <details><summary>逐条留存机会核算</summary><div class="cn-table-wrap"><table><thead><tr><th>信号日</th><th>股票</th><th>状态</th><th>退出日</th><th class="cn-num">机会净收益</th></tr></thead><tbody>${[...f.rows].reverse().map(r=>`<tr><td>${esc(r.date)}</td><td><a href="${esc(stockLink(r,c.key))}">${esc(r.ts_code.slice(0,6))} ${esc(r.name)}</a></td><td>${esc(r.status)}</td><td>${esc(r.exit_date||'—')}</td><td class="cn-num ${tone(r.pnl_pct)}">${signed(r.pnl_pct)}</td></tr>`).join('')}</tbody></table></div></details></section>`;
  }
  function periodRows(c) {
    return periods.map(([key,label]) => {
      const m=c.windows[key];
      if (!m) return `<tr><td>${label}</td><td colspan="5">无覆盖数据</td></tr>`;
      return `<tr><td>${label}${!m.coverage_complete?'<small class="cn-warn">历史不足，以下为已覆盖期</small>':''}</td><td>${esc(m.start)}<small>至 ${esc(m.end)} · ${m.sessions} 日</small></td><td class="cn-num ${tone(m.return_pct)}">${signed(m.return_pct)}</td><td class="cn-num">${pct(m.win_rate)}<small>${m.trades} 笔退出</small></td><td class="cn-num">${pf(m)}</td><td class="cn-num cn-bad">${pct(m.drawdown_pct)}</td></tr>`;
    }).join('');
  }
  function renderShell() {
    const overview = currentView === 'overview';
    const records=currentView==='history', product=Boolean(cardMap[currentView]);
    app.innerHTML = `${!overview?`<a class="cn-back" href="#overview" id="cn-back">${icon('arrow-left')}全部产品线</a>`:''}<div class="cn-page-head"><div><h1>${overview?'每日选股':records?'选股历史':monitor?'运行监测':'选股研究'}</h1><p class="cn-muted">${esc(data.expected_session)} 收盘口径 · 研究观察</p></div><div class="cn-header-actions"><button id="cn-monitor" aria-pressed="${monitor}">运行监测</button><button class="cn-icon" id="cn-refresh" title="刷新发布记录" aria-label="刷新发布记录">${icon('refresh-cw')}</button></div></div>
      <nav class="cn-workspace-nav" aria-label="研究工作台"><a href="#overview" data-nav="overview" ${overview?'aria-current="page"':''}>${icon('layout-grid')}今日选股</a><a href="#history" data-nav="history" ${records?'aria-current="page"':''}>${icon('calendar-days')}选股历史</a><a href="#monitor" data-nav="monitor" ${monitor?'aria-current="page"':''}>${icon('activity')}运行监测</a></nav>
      ${product?`<div class="cn-product-tabs" role="tablist" aria-label="选股产品线">${data.cards.map(c=>`<button role="tab" id="cn-tab-${c.key}" data-product="${c.key}" aria-controls="cn-panel" aria-selected="${c.key===active}" tabindex="${c.key===active?0:-1}" style="--cn-line:${c.color}">${esc(c.name)}</button>`).join('')}</div>`:''}
      <div id="cn-panel" ${product?`role="tabpanel" aria-labelledby="cn-tab-${active}"`:''}></div>
      <footer class="cn-footer"><p class="cn-muted">研究参考，非投资建议。历史模拟不保证未来收益，页面不发送交易订单。</p><small>页面生成 ${esc(data.built_at.replace('T',' ').slice(0,19))}（北京时间） · 各版本数据截至日单列 · <a href="${esc(asset)}data.json">研究数据</a> · <a href="${esc(asset)}build.json">发布版本</a> · <a href="${esc(root)}methodology.html">统计口径</a></small></footer>`;
    document.getElementById('cn-monitor').onclick=()=>navigate('monitor');
    app.querySelectorAll('[data-nav]').forEach(a=>a.onclick=e=>{e.preventDefault();navigate(a.dataset.nav);});
    const back=document.getElementById('cn-back');
    if(back) back.onclick=e=>{e.preventDefault();navigate('overview');};
    document.getElementById('cn-refresh').onclick=()=>location.reload();
    app.querySelectorAll('[data-product]').forEach(button=>{
      button.onclick=()=>navigate(button.dataset.product);
      button.onkeydown=e=>{
        const keys=data.cards.map(c=>c.key), i=keys.indexOf(button.dataset.product);
        let target;
        if(e.key==='ArrowRight') target=keys[(i+1)%keys.length];
        if(e.key==='ArrowLeft') target=keys[(i+keys.length-1)%keys.length];
        if(e.key==='Home') target=keys[0];
        if(e.key==='End') target=keys[keys.length-1];
        if(target){e.preventDefault();navigate(target);document.getElementById('cn-tab-'+target).focus();}
      };
    });
    if(overview) renderOverview(); else if(monitor) renderMonitor(); else if(records)renderRecords();else renderProduct();
    if(window.lucide) window.lucide.createIcons();
  }
  function navigate(key, writeHistory=true) {
    const next=writeHistory?view.marketRoute(key,market):'#'+key;
    market=view.routeMarket(next,app.dataset.market||'all');
    currentView=view.route(next,Object.keys(cardMap));
    monitor=currentView==='monitor';
    if(cardMap[currentView]) active=currentView;
    if(writeHistory && location.hash!==next) history.pushState(null,'',next);
    renderShell();
  }
  function renderOverview() {
    const panel=document.getElementById('cn-panel');
    panel.innerHTML=`<div class="cn-overview-tools"><label>市场 <select id="cn-overview-market"><option value="all">全市场</option><option value="sz">深圳主板</option><option value="sh">上海主板</option><option value="cy">创业板</option><option value="kc">科创板</option></select></label><span class="cn-muted">仓位与统计区间按产品单列 · 历史与当日名单分开标注</span></div>
      <div class="cn-card-grid">${data.cards.map(c=>{
        const s=view.snapshot(c,market,data.expected_session);
        return `<article class="cn-product-card" style="--cn-line:${c.color}" data-card="${c.key}">
          <header><h2><a href="#${c.key}" data-detail="${c.key}">${esc(c.name)}${c.edition?' · 2.0':''}</a></h2><a class="cn-card-arrow" href="#${c.key}" data-detail="${c.key}" aria-label="${esc(c.name)}详情" title="${esc(c.name)}详情">${icon('arrow-up-right')}</a></header>
          <p class="cn-card-date">${s.state==='pending_activation'?'待首次收盘筛选':s.archived?'历史归档':s.state==='blocked'?view.runLabel(s):s.timely?'盘后观察':'补生成记录'} · ${esc(s.date||(c.activation_pending?c.activation_date:'暂无记录'))}${s.stale?' <span class="cn-warn">非今日名单</span>':''}</p>
          ${!c.edition&&c.model_review?.state==='expired'&&s.state==='ready'?`<p class="cn-card-date cn-warn" title="${esc(view.reviewText(c))}">研究观察 · 复核待完成</p>`:''}
          <div class="cn-stock-list">${s.rows.length?s.rows.slice(0,8).map(r=>`<span class="cn-stock-entry"><a class="cn-stock" href="${esc(stockLink(r))}"><strong>${esc(r.ts_code.slice(0,6))}</strong><span>${esc(r.name||r.ts_code.slice(-2))}</span></a>${r.label?`<small class="cn-edition-tag">${esc(r.label)}</small>`:''}${evidenceButton(r)}</span>`).join(''):`<p class="cn-muted">${esc(s.state==='pending_activation'?s.message:s.state==='blocked'?s.message||'本次暂停选股':s.state==='ready'?'本次此市场无精选股票':'此市场暂无该版本记录')}</p>`}</div>
          ${s.rows.length>8?`<small>另有 ${s.rows.length-8} 只，详情中查看</small>`:''}
          <footer><span class="cn-muted">${c.edition?`模拟达标 ${c.edition.base.hits}/${c.edition.base.n} · ${pct(c.edition.base.rate)}`:c.opportunity_stats?`历史机会胜率 ${pct(c.opportunity_stats.win_rate)} · ${c.opportunity_stats.trades} 笔`:c.key==='manual'?`开发期胜率 ${pct(c.full.win_rate)} · ${c.full.trades} 笔`:`历史胜率 ${pct(c.full.win_rate)} · PF ${pf(c.full)}`}</span><a href="#${c.key}" data-detail="${c.key}">逻辑与回测</a></footer>
        </article>`;
      }).join('')}</div>
      <section class="cn-section"><div class="cn-chart-head"><h2>近期选股记录</h2><a href="#history" data-records>全部日期 ${icon('arrow-right')}</a></div>${recentRecords()}</section>
      <section class="cn-section"><div class="cn-chart-head"><h2>策略报告与每日监测</h2><a href="#monitor" id="cn-overview-monitor">原版账户窗口 ${icon('arrow-right')}</a></div><p class="cn-muted">2.0 模拟成交口径 · 信号 2025-07-01 至 2026-12-07 · 非实盘业绩</p><div class="cn-table-wrap"><table><thead><tr><th>策略</th><th>每日筛选</th><th>目标</th><th>达标 / 成交</th><th>盈利胜率</th><th>单笔均净</th><th>研究报告</th></tr></thead><tbody>${data.cards.map(c=>`<tr><td><a href="#${c.key}" data-detail="${c.key}">${esc(c.name)}</a></td><td>${status(c)}</td><td>${esc(c.edition?.goal||"开发期归档")}</td><td>${c.edition?c.edition.base.hits+" / "+c.edition.base.n:"不适用"}</td><td>${pct(c.edition?.win??c.full.win_rate)}</td><td>${signed(c.edition?.base.avg??c.full.mean_pnl)}</td><td>${c.report_pdf?`<a target="_blank" rel="noopener" href="${esc(asset+"reports/"+c.report_pdf)}" aria-label="${esc(c.name)}研究报告">PDF</a>`:""}</td></tr>`).join("")}</tbody></table></div></section>`;
    document.getElementById('cn-overview-market').value=market;
    document.getElementById('cn-overview-market').onchange=e=>{market=e.target.value;history.pushState(null,'',view.marketRoute('overview',market));renderOverview();if(window.lucide)window.lucide.createIcons();};
    const open=key=>{navigate(key);window.scrollTo({top:0});};
    panel.querySelectorAll('[data-detail]').forEach(a=>a.onclick=e=>{e.preventDefault();open(a.dataset.detail);});
    panel.querySelectorAll('[data-card]').forEach(card=>card.onclick=e=>{if(!e.target.closest('a,button'))open(card.dataset.card);});
    document.getElementById('cn-overview-monitor').onclick=e=>{e.preventDefault();navigate('monitor');};
    panel.querySelectorAll('[data-records]').forEach(a=>a.onclick=e=>{e.preventDefault();navigate(a.hash.slice(1));});
  }
  function recentRecords(){
    const page=view.historyPage(data.cards,data.history_sessions||[],{expected:data.expected_session,market,range:20,pageSize:5});
    const cellHtml=(cell,date)=>{
      if(cell.state==='inactive')return '<span class="cn-muted" title="当前版本在该日尚未启用，未倒填历史名单">未启用</span>';
      if(cell.state==='unknown'&&!cell.unfilteredTotal)return '<span class="cn-muted" title="该日没有留存记录">—</span>';
      const hidden=view.hiddenSummary(cell);
      const label=cell.state==='blocked'?view.runLabel(cell.run):hidden?'0 / '+cell.unfilteredTotal:cell.rows.some(r=>r.passed_v2===false)?'新版 0 · 对照 1':cell.count+' 只';
      return `<a href="#history?date=${date}&focus=${cell.key}&market=${market}&range=20" data-records>${label}</a>
        ${cell.rows.length?`<div class="cn-record-codes">${cell.rows.slice(0,3).map(r=>`<a href="${esc(stockLink(r,cell.key))}" title="${esc(r.ts_code+' '+r.name)}">${esc(r.ts_code.slice(0,6))}</a>`).join('')}</div>`:''}
        ${hidden?`<small>${esc(hidden)}</small><a href="#history?date=${date}&focus=${cell.key}&market=all&range=20" data-records title="显示该日全市场记录">查看全部</a>`:''}${cell.late?'<small>补生成</small>':''}`;
    };
    return `<div class="cn-table-wrap"><table class="cn-record-matrix"><thead><tr><th>信号日</th>${data.cards.map(c=>`<th class="cn-num">${esc(c.name)}</th>`).join('')}</tr></thead><tbody>${page.days.map(day=>`<tr><td><a href="#history?date=${day.date}&market=${market}&range=20" data-records>${day.date}</a></td>${day.cells.map(cell=>`<td class="cn-num">${cellHtml(cell,day.date)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }
  function mountRecords(product){
    if(!window.CN_SELECTION_HISTORY){document.getElementById('cn-records').textContent='历史记录暂不可用，请刷新页面。';return;}
    window.CN_SELECTION_HISTORY.mount(document.getElementById('cn-records'),{cards:data.cards,
      sessions:data.history_sessions||[],expected:data.expected_session,market,product,
      defaultDate:product?view.snapshot(cardMap[product],market,data.expected_session).date:'',
      stockLink,evidenceButton:r=>evidenceButton(r)+abcPoints(r),root,onMarket:value=>{market=value;}});
  }
  function renderRecords(){
    document.getElementById('cn-panel').innerHTML=`<div class="cn-chart-head"><h2>每日产品线记录</h2><details class="cn-legacy-links"><summary>旧市场档案</summary><nav aria-label="旧市场策略历史">${[['sz','深圳主板'],['sh','上海主板'],['cy','创业板'],['kc','科创板']].map(([m,n])=>`<a href="${esc(root+m+'/history.html')}">${n}</a>`).join('')}</nav></details></div><div id="cn-records"></div>`;
    mountRecords();
  }
  function editionPanel(c){
    const e=c.edition;
    if(!e)return '';
    const {base:b,stress:s,book:a}=e;
    const table=(heads,rows)=>`<div class="cn-table-wrap"><table><thead><tr>${heads.map(v=>`<th>${esc(v)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    const list=items=>`<ol>${items.map(x=>`<li>${esc(x)}</li>`).join('')}</ol>`;
    const ymd=x=>String(x).replace(/^(\d{4})(\d\d)(\d\d)$/,'$1-$2-$3');
    return `<section id="cn-performance" class="cn-section">
      <div class="cn-chart-head"><h2>${esc(e.name)} · 2.0 研究回测</h2><a class="cn-report" href="${esc(asset+'reports/'+e.pdf)}" target="_blank" rel="noopener">${icon('file-text')} 策略报告 PDF</a></div>
      <p class="cn-muted">信号 2025-07-01 至 2026-12-07 · 行情至 12-18 · ${esc(e.goal)} · 按卖出净收益，不按盘中最高价</p>
      <div class="cn-kpis">${[['达标 / 模拟成交',b.hits+' / '+b.n],['净收益达标率',pct(b.rate)],['扣费盈利胜率',pct(e.win)],['平均单笔净收益',signed(b.avg)],['最差单笔',signed(b.worst)]].map(([label,v])=>`<div class="cn-kpi"><label>${label}</label><strong>${esc(v)}</strong></div>`).join('')}</div>
      <p>${e.picks} 次提名，${e.picks-b.n} 次未买入。全部提名中 ${pct(b.hits/e.picks*100)} 最终达标。18 个月中有 ${b.months} 个月成交。</p>
      <p class="cn-notice">${esc(e.caveat)} 历史样本反复用于筛选，未经过独立实盘验证。</p>
      <div class="cn-chart-head"><h2>模拟净值 · 每笔固定初始本金 10%</h2><span>累计 ${signed(b.pp)} · 收盘最大回撤 ${signed(e.dd)} · PF ${num(e.pf)}</span></div>
      <canvas id="cn-edition-equity" class="cn-chart" role="img" aria-label="新版固定初始本金模拟净值"></canvas>
      <small>不复利，非年化。盈利因子为正收益合计除以负收益合计的绝对值。</small>
      <details><summary>年度与逐月交易频次</summary>${table(['信号归属','提名','未买','成交','达标','单笔均净','累计贡献'],[...e.periods,...e.months].map(r=>[r.period==='recent'?'其中：2026-08-07 起':r.period,r.signals,r.rejected,r.n,r.goal,r.n?signed(r.avg):'无成交',signed(r.pp)]))}</details>
      </section>
      <section id="cn-logic" class="cn-section cn-financial-grid"><div><h2>金融逻辑与筛选过程</h2>${list(e.process)}</div><div><h2>操作思路与执行边界</h2>${list(e.operation)}</div></section>
      <section class="cn-section"><h2>新版改变了什么？</h2><p>${esc(e.insight)}</p>
      <p class="cn-muted">2025-07-01 至 ${ymd(e.compare[0].end)} 的交集，按新版退出规则统一重算，非原网页账户收益。</p>
      ${table(['名单','提名','未定价','成交','达标','达标率','单笔均净'],e.compare.map((r,i)=>[i?'新版':'原网页',r.signals,r.unknown,r.closed,r.hits,pct(r.rate),signed(r.avg)]))}
      <h2>交易摩擦与资金约束</h2>${table(['情景','达标 / 成交','达标率','单笔均净','最差单笔','累计贡献'],[b,s].map((r,i)=>[i?'联合压力':'基准',r.hits+' / '+r.n,pct(r.rate),signed(r.avg),signed(r.worst),signed(r.pp)]))}
      <p>往返成本由 0.50 提升到 0.80 个百分点，买价上移 0.30% 后向上取分，${c.key==='abc'?'收紧跌停处理，跳空止盈封顶，605111 模拟买价以日高为界':'止盈多穿一分才计触发'}。开盘价仅作模拟，未验证排队与成交容量。</p>
      <p>另按入场前权益每票 ${a.size}%，${a.size===10?'允许重叠':'同一时间只持一批'}：纳入 ${a.n} 笔，达标 ${a.hits} 笔，跳过 ${a.skipped} 笔（其中 ${a.missed_hits} 笔达标），最大收盘回撤 ${signed(a.dd)}。与上方固定初本口径不同。</p>
      <details><summary>最好与最差个案 · 证据边界</summary>
      ${table(['基础情景','信号日','股票','退出日','净收益','压力净收益'],[e.best,e.worst].map((r,i)=>[i?'最低':'最高',ymd(r.date),r.code,ymd(r.end),signed(r.net),signed(r.stress)]))}
      <p>按单笔净收益机械选择两个极端，压力情景可能改变退出日。18 个月分组重抽一万次，达标比例的中间 95% 范围为 ${pct(b.low)} 至 ${pct(b.high)}，不能消除研究筛选偏差。</p></details>
      <p class="cn-notice">${esc(e.risk)}。${esc(e.pilot)}</p><small>本地行情、Tushare 缓存与 2026-12-21 冻结研究记录。仅供技术评估，不构成投资建议。</small></section>
      <section class="cn-section"><h2>原版归档 · ${esc(c.version)}</h2><p class="cn-muted">以下账户及规则仅对应原版，未拼接新版候选或收益。</p></section>`;
  }
  function renderProduct() {
    const c=cardMap[active], panel=document.getElementById('cn-panel');
    panel.innerHTML=`<div class="cn-title-line"><h2>${esc(c.name)}${c.edition?" · 2.0":""}</h2>${status(c)}</div><p class="cn-muted cn-model">${esc(c.edition?.model||c.model)}<small>${esc(c.live_version||c.version)}</small></p>
      <p>${esc(c.edition?.thesis||c.thesis)}</p>
      <div class="cn-notice">${esc(c.signal_message)}${c.key==='manual'?`<br>${esc(c.reference_label)}`:''}</div>
      ${c.report_pdf?`<p class="cn-report-link"><a href="${esc(asset+'reports/'+c.report_pdf)}" target="_blank" rel="noopener">${icon('file-text')} ${esc(c.name)} · 策略研究报告 PDF</a></p>`:''}${c.edition?'':reviewNotice(c)}
      ${c.daily_run?`<div class="cn-toolbar"><span>最近筛选 ${esc(c.daily_run.date)}</span><span>候选 ${c.daily_run.pool_rows??'未完成'} 只 · 精选 ${c.daily_run.passed_rows??c.daily_run.selected_rows} 只${c.edition&&c.key==='first_open'?' · 另保留 1.0 对照':''}</span><span class="cn-muted">记录于 ${esc(c.daily_run.captured_at.replace('T',' ').slice(0,19))}</span></div>`:''}
      <nav class="cn-section-links" aria-label="产品详情章节"><a href="#${active}" data-section="cn-records">${icon('list')}观察记录</a><a href="#${active}" data-section="cn-performance">${icon('chart-no-axes-combined')}回测表现</a><a href="#${active}" data-section="cn-logic">${icon('book-open')}逻辑与执行</a></nav>
      <section class="cn-section"><div class="cn-chart-head"><h2>观察名单与历史记录</h2><a href="#history?product=${active}" data-all-history>五线历史总览 ${icon('arrow-right')}</a></div><div id="cn-records"></div></section>
      ${trackingSection(active)}
      ${editionPanel(c)}
      ${c.edition?'<details id="cn-archive-fold"><summary>展开原版账户、表现与交易规则</summary>':''}
      ${forwardSection(c)}
      <section id="${c.edition?'cn-archive':'cn-performance'}" class="cn-section">
      <div class="cn-chart-head"><h2>${c.key==='manual'?'精选确认 · 开发期模拟':'历史模拟表现'}</h2><span class="cn-muted">信号截至 ${esc(c.signal_asof)} · 账户截至 ${esc(c.account_asof)}</span></div>
      ${c.opportunity_stats?`<p class="cn-notice">全部历史精选机会：${c.opportunity_stats.trades} 笔，扣费盈利 ${c.opportunity_stats.wins} 笔，胜率 ${pct(c.opportunity_stats.win_rate)}，PF ${pf(c.opportunity_stats)}。下列资金账户仅统计实际分配模拟仓位的 ${c.full.trades} 笔，账户胜率 ${pct(c.full.win_rate)}，不是全部选股胜率。</p>`:''}
      ${kpis(c.full)}<small>每只股票 ${num(c.allocation_pct,0)}% 仓位 · ${c.allocation_pct===10?'允许多笔重叠，不中途换股':c.key==='bottom'?'同批最多两只，不加杠杆':'同一时间一批'} · 历史模拟，非实盘收益</small>
      <canvas id="cn-equity" class="cn-chart" role="img" aria-label="${esc(c.name)}历史模拟账户净值曲线"></canvas>
      <p class="cn-muted">${esc(c.reference_note)}</p>
      ${abcDiagnostics(c)}
      ${c.version_comparison?releaseComparison(c):''}
      ${c.upgrade_study?manualComparison(c):''}
      <section class="cn-section"><div class="cn-chart-head"><h2>滚动表现</h2><button id="cn-open-monitor">查看五线监测</button></div><div class="cn-table-wrap"><table><thead><tr><th>窗口</th><th>实际覆盖</th><th class="cn-num">账户收益</th><th class="cn-num">盈利胜率</th><th class="cn-num">PF</th><th class="cn-num">最大回撤</th></tr></thead><tbody>${periodRows(c)}</tbody></table></div><p class="cn-muted">截至各账户最近数据日回看，不以今天冒充最新回测。胜率按窗口内退出计，收益包含跨窗持仓的净值变化。</p></section>
      </section><section id="${c.edition?'cn-old-logic':'cn-logic'}" class="cn-section cn-financial-grid"><div><h2>${c.edition?'原版筛选过程':'金融逻辑与筛选过程'}</h2><ol>${c.process.map(x=>`<li>${esc(x)}</li>`).join('')}</ol></div><div><h2>${c.edition?'原版交易规则':'操作思路与执行边界'}</h2><ol>${c.operation.map(x=>`<li>${esc(x)}</li>`).join('')}</ol></div></section><p class="cn-notice">${esc(c.limitation)}</p>
      ${c.edition?'</details>':''}${c.key==='manual'?rulesSection(c):''}<details><summary>原版统计定义与风险说明</summary>${Object.entries(data.methodology).map(([,v])=>`<p class="cn-muted">${esc(v)}</p>`).join('')}</details>`;
    document.getElementById('cn-open-monitor').onclick=()=>navigate('monitor');
    panel.querySelector('[data-all-history]').onclick=e=>{e.preventDefault();navigate('history?product='+active);};
    panel.querySelectorAll('[data-section]').forEach(a=>a.onclick=e=>{e.preventDefault();document.getElementById(a.dataset.section).scrollIntoView({block:'start'});});
    const fold=panel.querySelector('#cn-archive-fold');
    if(fold)fold.ontoggle=()=>{if(fold.open)requestAnimationFrame(()=>drawChart(c));};
    mountRecords(active);
    requestAnimationFrame(()=>drawChart(c));
  }
  function abcDiagnostics(c) {
    if(!c.abc_diagnostics)return '';
    const labels={'2025H2':'2025下半年','2026':'2026主回测段','recent':'近期诊断（覆盖不连续）'};
    return `<section class="cn-section"><h2>分段检验与近期风险</h2><p class="cn-notice">${esc(c.abc_recent_warning)}</p><div class="cn-table-wrap"><table><thead><tr><th>区间</th><th>信号日期</th><th>笔数</th><th>盈利胜率</th><th>PF</th><th>10%账户收益</th><th>最大回撤</th></tr></thead><tbody>${c.abc_diagnostics.map(r=>`<tr><td>${esc(labels[r.period]||r.period)}</td><td>${esc(r.start)} 至 ${esc(r.end)}</td><td>${r.fills}</td><td>${pct(r.win_rate)}</td><td>${num(r.profit_factor)}</td><td class="${tone(r.return_pct)}">${signed(r.return_pct)}</td><td>${pct(r.drawdown_pct)}</td></tr>`).join('')}</tbody></table></div><p class="cn-muted">各段独立起始账户，不能相加或拼接净值；胜率指扣费后盈利，不是涨停命中率。</p></section>`;
  }
  function releaseComparison(c) {
    const study=c.version_comparison;
    return `<section class="cn-section"><h2>本次升级对比</h2><p class="cn-muted">同一历史区间、相同候选资格与交易规则，每次买入50%仓位；仅升级联合排序输入。以下是开发期对照，不是独立留出测试。</p><div class="cn-table-wrap"><table class="cn-release-table"><thead><tr><th>版本</th><th class="cn-num">已结算</th><th class="cn-num">盈利胜率</th><th class="cn-num">PF</th><th class="cn-num">账户收益</th><th class="cn-num">最大回撤</th></tr></thead><tbody>${[['升级前',study.previous],['趋势结构与板块联动',study.current]].map(([label,m])=>`<tr><td>${label}</td><td class="cn-num">${m.trades}</td><td class="cn-num">${pct(m.win_rate)}</td><td class="cn-num">${pf(m)}</td><td class="cn-num">${signed(m.return_pct)}</td><td class="cn-num">${pct(m.drawdown_pct)}</td></tr>`).join('')}</tbody></table></div><p class="cn-muted">${study.planned_days} 次盘后观察，${study.confirmed_plans} 次通过开盘确认。忽略资金占用的全部确认机会胜率为 ${pct(study.confirmed_win_rate)}，不能与实际入账胜率混用。</p></section>`;
  }
  function manualComparison(c) {
    const rows=c.upgrade_study.rows.filter(r=>r.period==='full');
    return `<section class="cn-section"><h2>精选确认方案对比</h2><p class="cn-muted">2024-08-01 至 2026-04-29 的信号，账户结算至 2026-05-11；两种方案均按每次买入50%仓位、相同交易费用逐笔重算。以下为开发期比较，不是独立留出集或实盘。</p><div class="cn-table-wrap"><table><thead><tr><th>方案</th><th class="cn-num">笔数</th><th class="cn-num">盈利胜率</th><th class="cn-num">PF</th><th class="cn-num">账户收益</th><th class="cn-num">最大回撤</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${r.arm==='consensus'?'规则共识参照':'共识 + 承接确认'}</td><td class="cn-num">${r.trades}</td><td class="cn-num">${pct(r.win_pct)}</td><td class="cn-num">${num(r.pf)}</td><td class="cn-num">${signed(r.return_pct)}</td><td class="cn-num">${pct(r.dd_pct)}</td></tr>`).join('')}</tbody></table></div><p class="cn-muted">确认方案的精度和回撤有所改善，但交易减少，累计收益也降低。当前规则代码的前向验证仍在建立，不能将29笔开发样本外推为稳定收益。</p></section>`;
  }
  function rulesSection(c) {
    return `<section class="cn-section"><h2>规则来源与独立表现</h2><p class="cn-muted">单一来源不再单独发出精选信号；它们作为不同机制的组合证据，接受统一承接确认。以下为各来源独立运行的历史审计，不是当前组合绩效。</p><div class="cn-table-wrap"><table><thead><tr><th>市场 / 规则</th><th>机制</th><th>处理</th><th class="cn-num">样本</th><th class="cn-num">胜率</th><th class="cn-num">PF / 压力PF</th></tr></thead><tbody>${c.rules.map(r=>`<tr><td><a href="${esc(root+r.market+'/strategy/'+encodeURIComponent(r.strategy)+'.html')}">${esc(r.source)}</a></td><td>${esc(r.family)}</td><td>${esc(r.stage)}</td><td class="cn-num">${r.trades}</td><td class="cn-num">${pct(r.win_rate)}</td><td class="cn-num">${num(r.profit_factor)} / ${num(r.stress_pf)}</td></tr>`).join('')}</tbody></table></div></section>`;
  }
  function forwardMonitor() {
    return `<section class="cn-section"><h2>原版 · 盘前留存名单账户（手工精选继续原规则）</h2><p class="cn-muted">ABC每票10%，其余产品每票50%，按各自规则作日线模拟核算；不与开发期回测拼接，不等于实际成交。各行采用独立账户，小样本不认证实盘能力。</p><div class="cn-table-wrap"><table><thead><tr><th>产品线 / 仓位</th><th>核算截至</th><th class="cn-num">已结算</th><th class="cn-num">盈利胜率</th><th class="cn-num">收益</th><th class="cn-num">最大回撤</th></tr></thead><tbody>${data.cards.map(c=>{const f=c.forward,a=f?.account;return `<tr><td><a href="#${c.key}" data-open="${c.key}">${esc(c.name)}</a><small>每票${num(c.allocation_pct,0)}%</small></td><td>${esc(f?.account_asof||'暂无名单')}</td><td class="cn-num">${a?.trades??'—'}${a&&a.trades<20?'<small>小样本</small>':''}</td><td class="cn-num">${pct(a?.win_rate)}</td><td class="cn-num ${tone(a?.return_pct)}">${signed(a?.return_pct)}</td><td class="cn-num">${pct(a?.drawdown_pct)}</td></tr>`;}).join('')}</tbody></table></div></section>`;
  }
  function renderMonitor() {
    const panel=document.getElementById('cn-panel');
    panel.removeAttribute('aria-labelledby');
    panel.setAttribute('aria-label','五条产品线运行监测');
    panel.innerHTML=`<h2>历史账户窗口 · 原版归档</h2><p class="cn-muted">当前四条新版模拟业绩见各策略详情，以下为原版及手工精选账户</p><div class="cn-notice">数据中断、样本不足与策略承压分开处理。目前没有任何一条线被认证为可直接实盘。盘前留存名单单独核算；以下历史窗口仍以各账户截止日计算。</div><div class="cn-table-wrap"><table class="cn-health-table"><thead><tr><th>产品线 / 版本</th><th>监测状态</th>${periods.map(([,label])=>`<th class="cn-num">${label}<small>收益 / 胜率</small></th>`).join('')}</tr></thead><tbody>${data.cards.map(c=>`<tr><td><a href="#${c.key}" data-open="${c.key}">${esc(c.name)}</a><small>账户至 ${esc(c.account_asof)}</small>${c.key==='manual'?'<small>精选开发测试</small>':''}</td><td>${status(c)}<small>截止当时：${esc(c.health.performance)}</small><small>历史回测信号距今 ${c.health.lag_sessions} 个交易日</small></td>${periods.map(([key])=>{const m=c.windows[key];return m?`<td class="cn-num"><strong class="${tone(m.return_pct)}">${signed(m.return_pct)}</strong><br>${pct(m.win_rate)}<small>${m.trades} 笔${m.trades<20?' · 小样本':''}</small>${!m.coverage_complete?'<small class="cn-warn">窗口未满</small>':''}</td>`:'<td>无记录</td>';}).join('')}</tr>`).join('')}</tbody></table></div>
      <section class="cn-section"><h2>近三个月窗口的历史变化</h2><div class="cn-toolbar"><label>产品线 <select id="cn-monitor-product">${data.cards.map(c=>`<option value="${c.key}" ${active===c.key?'selected':''}>${esc(c.name)}</option>`).join('')}</select></label></div><p class="cn-muted">沿同一连续账户，每5个交易日观察一次当时近三个月表现；这是历史回看，不是前向影子盘。</p><div class="cn-table-wrap"><table class="cn-history"><thead><tr><th>统计截至</th><th>实际窗口起点</th><th class="cn-num">收益</th><th class="cn-num">胜率</th><th class="cn-num">退出数</th><th class="cn-num">PF</th><th class="cn-num">回撤</th></tr></thead><tbody id="cn-health-history"></tbody></table></div></section><details open><summary>怎样解读状态</summary>${['status','windows','returns','wins','forward'].map(k=>`<p class="cn-muted">${esc(data.methodology[k])}</p>`).join('')}</details>`;
    panel.querySelector('.cn-notice').textContent='数据中断、模型待复核与策略承压分开处理。盘前留存名单已单独核算，不与开发期回测拼接；历史窗口仍以各账户截止日计算。目前没有任何一条线被认证为可直接实盘。';
    panel.insertAdjacentHTML('afterbegin', trackingSection()+forwardMonitor());
    panel.querySelectorAll('[data-open]').forEach(a=>a.onclick=e=>{e.preventDefault();navigate(a.dataset.open);});
    document.getElementById('cn-monitor-product').onchange=e=>{active=e.target.value;renderHistory();};
    renderHistory();
  }
  function renderHistory() {
    document.getElementById('cn-health-history').innerHTML=[...cardMap[active].history].reverse().map(m=>`<tr><td>${esc(m.date)}</td><td>${esc(m.start)}</td><td class="cn-num ${tone(m.return_pct)}">${signed(m.return_pct)}</td><td class="cn-num">${pct(m.win_rate)}</td><td class="cn-num">${m.trades}</td><td class="cn-num">${pf(m)}</td><td class="cn-num">${pct(m.drawdown_pct)}</td></tr>`).join('');
  }
  function drawChart(c,id="cn-equity") {
    if(c?.edition)drawChart({...c.edition,color:c.color},"cn-edition-equity");
    const canvas=document.getElementById(id);
    if(!canvas) return;
    const box=canvas.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
    if(box.width<=0) return;
    canvas.width=Math.round(box.width*dpr);canvas.height=Math.round(box.height*dpr);
    const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
    const w=box.width,h=box.height,left=52,right=w-10,top=20,bottom=h-30;
    const values=c.equity.map(p=>p.equity), lo=Math.min(1,...values),hi=Math.max(1,...values), pad=Math.max((hi-lo)*.12,.01);
    const y=v=>bottom-(v-lo+pad)/(hi-lo+pad*2)*(bottom-top),x=i=>left+i/Math.max(1,values.length-1)*(right-left);
    ctx.font='12px system-ui';ctx.lineWidth=1;ctx.fillStyle='#9FB0C6';
    for(let i=0;i<4;i++){const v=lo-pad+(hi-lo+2*pad)*i/3, yy=y(v);ctx.strokeStyle='#253346';ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(right,yy);ctx.stroke();ctx.fillText(v.toFixed(2),0,yy+4);}
    ctx.setLineDash([4,4]);ctx.strokeStyle='#63728A';ctx.beginPath();ctx.moveTo(left,y(1));ctx.lineTo(right,y(1));ctx.stroke();ctx.setLineDash([]);
    ctx.strokeStyle=c.color;ctx.lineWidth=2;ctx.beginPath();values.forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));ctx.stroke();
    ctx.fillText(c.equity[0].date,left,h-6);ctx.textAlign='right';ctx.fillText(c.equity.at(-1).date,right,h-6);
  }
  window.addEventListener('hashchange',()=>navigate(location.hash.slice(1),false));
  window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{if(!monitor)drawChart(cardMap[active]);},100);});
  renderShell();
})();
