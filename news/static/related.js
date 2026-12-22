// Both scripts are deferred, so the selection snapshot is read only after it loads.
(() => {
    const report = JSON.parse(document.getElementById('report-evidence').textContent);
    const selection = window.CN_OBSERVATIONS;
    const status = document.getElementById('observation-status');
    const rows = document.getElementById('observation-rows');
    if (!selection || !Array.isArray(selection.signals)) return;
    if (selection.date !== report.date) {
        status.textContent = '最新名单与本期早报日期不同，暂停关联。';
        return;
    }
    if (!selection.signals.length) {
        status.textContent = selection.incomplete?.length ? '部分名单待核对：'+selection.incomplete.join('、') : report.date + ' 正式名单为空。';
        return;
    }

    const stocks = new Map();
    for (const signal of selection.signals) {
        if (!signal || signal.date !== report.date || typeof signal.ts_code !== 'string'
            || !/^\d{6}\.(SZ|SH|BJ)$/.test(signal.ts_code)
            || typeof signal.name !== 'string' || !signal.name.trim() || !signal.product_name) continue;
        if (!stocks.has(signal.ts_code)) {
            stocks.set(signal.ts_code, {name: signal.name.trim(), products: []});
        }
        const stock = stocks.get(signal.ts_code);
        stock.products.push([signal.product_name, signal.label].filter(Boolean).join(' '));
    }
    if (!stocks.size) {
        status.textContent = '没有可核对的同日记录，暂停关联。';
        return;
    }
    const generated = selection.generated_at || '';
    const selectionTime = /T.*(?:Z|[+-]\d\d:\d\d)$/.test(generated) ? Date.parse(generated) : NaN;
    status.textContent = report.date + ' · 同日关联 ' + stocks.size + ' 只 · ' +
        (Number.isFinite(selectionTime) ? '名单页生成于 ' + generated : '名单与资讯更新先后未核实');

    function append(parent, tag, text, className = '') {
        const el = document.createElement(tag);
        el.className = className;
        el.textContent = text;
        parent.append(el);
        return el;
    }

    function available(stamp) {
        if (!stamp) return '可用时间未核实';
        const sameDay = stamp.startsWith(report.date + 'T') && stamp.endsWith('+08:00');
        return (sameDay ? stamp.slice(11, 19) : stamp) + ' 可用';
    }

    const events = {U: '涨停', D: '跌停', Z: '炸板'};
    for (const [code, stock] of stocks) {
        const row = append(rows, 'div', '', 'observation');
        const title = append(row, 'h3', '');
        const detail = append(title, 'a', stock.name + ' · ' + code);
        const match = selection.signals.find(s=>s.ts_code===code);
        detail.href = '../analyzer/search.html?' + new URLSearchParams({q:code.slice(0,6),signal:report.date,product:match.product||'',version:match.version||''});
        append(row, 'p', stock.products.join(' / '), 'products');
        const event = events[report.limits[code]];
        if (event) append(row, 'p', [event, 'Tushare 涨跌停榜', available(report.limits_verified)].join(' · '));
        stock.industry = append(row, 'p', '申万一级：暂无可核验的同日行情', 'data-note');

        const [number, exchange] = code.split('.');
        const ticker = new RegExp('(?:^|[^0-9a-z.])(?:' + exchange + ')?' + number
            + '(?:\\.' + exchange + ')?(?![0-9a-z]|\\.[0-9a-z]|元|股|万|亿)', 'i');
        let matched = 0;
        for (const story of report.stories) {
            const byCode = ticker.test(story.title);
            if (!byCode && (stock.name.length < 3 || !story.title.includes(stock.name))) continue;
            const item = append(row, 'div', '', 'news-item-compact');
            const link = append(item, story.url ? 'a' : 'span', story.title);
            if (story.url) {
                link.href = story.url;
                link.target = '_blank';
                link.rel = 'noopener noreferrer';
            }
            const info = [byCode ? '代码命中' : '简称命中，待核', story.source];
            if (story.pub_time) info.push('来源标注 ' + story.pub_time);
            info.push('采集 ' + story.fetch_time);
            // Legacy cache timestamps are local Shanghai time without an offset.
            let stamp = story.fetch_time.replace(' ', 'T');
            if (!/(?:Z|[+-]\d\d:\d\d)$/.test(stamp)) stamp += '+08:00';
            const delta = Date.parse(stamp) - selectionTime;
            const captured = match?.captured_at;
            if (captured && Number.isFinite(Date.parse(captured))) {
                info.push(Date.parse(stamp)>Date.parse(captured)?'晚于该笔留存':'不晚于该笔留存，非模型使用证明');
            }
            if (delta > 0) info.push('名单页生成后采集');
            if (delta < 0) info.push('名单页生成前采集');
            append(item, 'small', info.join(' · '), 'story-time');
            matched++;
        }
        if (!matched) append(row, 'p', report.stories.length
            ? '同日采集的标题中未找到直接提及。' : '暂无可核验采集时间的同日标题。', 'data-note');
    }

    // Never join a later refresh to a cached earlier edition, even on the same date.
    if (location.protocol === 'file:') return;
    fetch('industry_heat.json').then(response => response.ok ? response.json() : null).then(heat => {
        if (!heat || heat.status !== 'current' || heat.snapshot_id !== report.snapshot_id
            || heat.classification !== 'SW_L1' || heat.trade_date !== report.date.replaceAll('-', '')) return;
        const industries = new Map(heat.industries.map(item => [item.l1_code, item]));
        for (const [code, stock] of stocks) {
            const item = industries.get(heat.members[code]);
            if (!item) continue;
            const pct = (item.pct_change > 0 ? '+' : '') + item.pct_change.toFixed(2) + '%';
            stock.industry.textContent = ['申万一级 ' + item.name + ' ' + pct, '涨幅第 ' + item.rank,
                'Tushare sw_daily', available(heat.verified_from)].join(' · ');
        }
    }).catch(() => { /* The remaining evidence is independent of this optional snapshot. */ });
})();
