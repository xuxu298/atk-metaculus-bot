#!/usr/bin/env python3
"""Bot dự báo Metaculus của ATK (P-05). Bộ não: `claude -p` (có WebSearch/WebFetch).

  python3 bot.py --giai bot-testing-area            # chạy khô: chỉ ghi payload vào ket-qua/
  python3 bot.py --giai minibench --gui             # gửi thật (cần METACULUS_TOKEN)
  python3 bot.py --post 46224                       # 1 câu

Token: biến môi trường METACULUS_TOKEN hoặc ~/.config/atk-metaculus.env (KHO mục K67).
Không có token thì không bao giờ gửi. Câu đã có dự báo của bot (my_forecasts) thì bỏ qua.
"""
import argparse, datetime as dt, json, os, re, subprocess, sys, time, urllib.parse, urllib.request
import numpy as np

API = 'https://www.metaculus.com/api'
GOC = os.path.dirname(os.path.abspath(__file__))
UA = 'atk-forecast-bot/0.1'


def token():
    t = os.environ.get('METACULUS_TOKEN')
    p = os.path.expanduser('~/.config/atk-metaculus.env')
    if not t and os.path.exists(p):
        for d in open(p):
            if d.startswith('METACULUS_TOKEN='):
                t = d.split('=', 1)[1].strip().strip('"')
    return t or None


def http(url, data=None, tok=None):
    h = {'User-Agent': UA, 'Accept': 'application/json'}
    if tok:
        h['Authorization'] = 'Token ' + tok
    if data is not None:
        h['Content-Type'] = 'application/json'
        data = json.dumps(data).encode()
    r = urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=60)
    b = r.read()
    return json.loads(b) if b else {}


def cau_mo(giai, tok):
    q = urllib.parse.urlencode({'limit': 50, 'tournaments': giai, 'statuses': 'open',
                                'forecast_type': 'binary,multiple_choice,numeric,discrete',
                                'include_description': 'true', 'order_by': '-hotness'})
    return [p for p in http(f'{API}/posts/?{q}', tok=tok).get('results', []) if p.get('question')]


# ---------------- bộ não ----------------
CHUNG = """You are a careful superforecaster. Today is {hom_nay} (UTC).
Question: {title}
Background: {description}
Resolution criteria: {resolution_criteria}
Fine print: {fine_print}
{them}
Steps: (1) use web search to find the latest relevant facts and the status quo; (2) consider base rates
and the time left until {dong}; (3) the world changes slowly most of the time, so weight the status quo.
Write a short rationale (max 150 words, cite what you found with dates), then on the LAST line output
exactly one line starting with JSON: followed by {mau}"""

MAU = {
    'binary': 'a JSON object {"p": <probability YES between 0.01 and 0.99>}',
    'multiple_choice': 'a JSON object {"p": {<each option exactly as written>: <probability>}} summing to 1',
    'numeric': 'a JSON object {"q": {"5": v, "10": v, "20": v, "40": v, "50": v, "60": v, "80": v, "90": v, "95": v}} '
               'giving your percentiles in the question units (increasing values)',
}
MAU['discrete'] = MAU['numeric']


def hoi_nao(q, mo_hinh):
    them = ''
    if q['type'] == 'multiple_choice':
        them = 'Options: ' + json.dumps(q['options'], ensure_ascii=False)
    if q['type'] in ('numeric', 'discrete'):
        s = q['scaling']
        them = (f"Units: {q.get('unit') or '-'}. Question range {s['range_min']} to {s['range_max']}; "
                f"lower bound {'open' if q['open_lower_bound'] else 'closed'}, upper bound "
                f"{'open' if q['open_upper_bound'] else 'closed'}.")
    p = CHUNG.format(hom_nay=dt.datetime.utcnow().strftime('%Y-%m-%d'), title=q['title'],
                     description=(q.get('description') or '')[:4000],
                     resolution_criteria=q.get('resolution_criteria') or '',
                     fine_print=(q.get('fine_print') or '')[:1500], them=them,
                     dong=q.get('scheduled_resolve_time') or q.get('scheduled_close_time'), mau=MAU[q['type']])
    r = subprocess.run(['claude', '-p', '--model', mo_hinh, '--allowedTools', 'WebSearch,WebFetch', '--', p],
                       capture_output=True, text=True, timeout=900)
    ra = r.stdout.strip()
    m = [d for d in ra.splitlines() if d.strip().startswith('JSON:')]
    if not m:
        raise ValueError(f'não không trả dòng JSON (mã {r.returncode}): ' + (ra or r.stderr)[-300:])
    return json.loads(m[-1].split('JSON:', 1)[1].strip()), ra


# ---------------- dựng payload ----------------
def vi_tri(v, s):
    lo, hi, z = s['range_min'], s['range_max'], s.get('zero_point')
    if z is None:
        return (v - lo) / (hi - lo)
    d = (hi - z) / (lo - z)
    if v == z:
        v += 1e-10
    return (np.log((v - lo) * (d - 1) + (hi - lo)) - np.log(hi - lo)) / np.log(d)


def chuan_hoa(cdf, lo_mo, hi_mo):
    """Theo _standardize_cdf của Metaculus/metac-bot-template (bản 03/12/2026)."""
    cdf = np.array(cdf, dtype=float)
    a = 0 if lo_mo else cdf[0]
    b = 1.0 if hi_mo else cdf[-1]
    n = len(cdf)
    for i in range(n):
        F, x = (cdf[i] - a) / (b - a), i / (n - 1)
        if lo_mo and hi_mo:
            cdf[i] = 0.988 * F + 0.01 * x + 0.001
        elif lo_mo:
            cdf[i] = 0.989 * F + 0.01 * x + 0.001
        elif hi_mo:
            cdf[i] = 0.989 * F + 0.01 * x
        else:
            cdf[i] = 0.99 * F + 0.01 * x
    pmf = np.diff(cdf, prepend=0, append=1)
    tran = 0.2 * (200 / (n - 1)) * 0.95
    cat = lambda k: np.concatenate([pmf[:1], np.minimum(tran, k * pmf[1:-1]), pmf[-1:]])
    lo = hi = k = 1.0
    while cat(hi).sum() < 1.0:
        hi *= 1.2
    for _ in range(100):
        k = (lo + hi) / 2
        t = cat(k).sum()
        lo, hi = (k, hi) if t < 1 else (lo, k)
        if t == 1 or hi - lo < 2e-5:
            break
    pmf = cat(k)
    pmf[1:-1] *= (cdf[-1] - cdf[0]) / pmf[1:-1].sum()
    return np.round(np.cumsum(pmf)[:-1], 10).tolist()


def cdf_tu_phan_vi(q, pv):
    s = q['scaling']
    lo_mo, hi_mo = q['open_lower_bound'], q['open_upper_bound']
    diem = sorted((float(k) / 100, float(v)) for k, v in pv.items())
    vals = np.maximum.accumulate([v for _, v in diem])  # ép tăng dần
    neo = [(vi_tri(v, s), p) for (p, _), v in zip(diem, vals)]
    # đuôi giống mẫu chính thức: biên đóng ⇒ 0/1 tại biên; biên mở ⇒ nửa đường tới 0/100
    if not lo_mo:
        neo = [(0.0, 0.0)] + [(max(x, 1e-6), p) for x, p in neo]
    elif neo[0][0] > 0:
        neo = [(0.0, neo[0][1] / 2)] + neo
    if not hi_mo:
        neo = [(min(x, 1 - 1e-6), p) for x, p in neo] + [(1.0, 1.0)]
    elif neo[-1][0] < 1:
        neo = neo + [(1.0, 1 - (1 - neo[-1][1]) / 2)]
    xs, ps = zip(*sorted(neo))
    xs = np.array(xs) + np.arange(len(xs)) * 1e-9  # tránh trùng vị trí
    luoi = np.linspace(0, 1, s['inbound_outcome_count'] + 1)
    return chuan_hoa(np.interp(luoi, xs, ps), lo_mo, hi_mo)


def payload(q, ra):
    t = q['type']
    if t == 'binary':
        return {'probability_yes': float(min(0.99, max(0.01, ra['p']))), 'probability_yes_per_category': None,
                'continuous_cdf': None}
    if t == 'multiple_choice':
        p = {o: max(0.005, float(ra['p'].get(o, 0))) for o in q['options']}
        tong = sum(p.values())
        return {'probability_yes': None, 'probability_yes_per_category': {o: v / tong for o, v in p.items()},
                'continuous_cdf': None}
    return {'probability_yes': None, 'probability_yes_per_category': None, 'continuous_cdf': cdf_tu_phan_vi(q, ra['q'])}


def kiem(q, pl):
    """Kiểm payload theo luật API trước khi gửi; trả danh sách lỗi."""
    loi = []
    if q['type'] == 'binary' and not 0.001 <= pl['probability_yes'] <= 0.999:
        loi.append('p ngoài [0.001, 0.999]')
    if q['type'] == 'multiple_choice' and abs(sum(pl['probability_yes_per_category'].values()) - 1) > 1e-6:
        loi.append('tổng MC khác 1')
    if q['type'] in ('numeric', 'discrete'):
        c = np.array(pl['continuous_cdf'])
        n = q['scaling']['inbound_outcome_count']
        if len(c) != n + 1: loi.append(f'cdf dài {len(c)} != {n + 1}')
        if np.any(np.diff(c) < 0.01 / n - 1e-9): loi.append('cdf tăng chưa đủ bước tối thiểu')
        if np.any(np.diff(c) > 0.2 * 200 / n + 1e-9): loi.append('cdf vượt bước tối đa')
        if q['open_lower_bound'] and c[0] < 0.001 - 1e-9: loi.append('biên dưới mở nhưng cdf[0] < 0.001')
        if not q['open_lower_bound'] and c[0] != 0: loi.append('biên dưới đóng nhưng cdf[0] != 0')
        if q['open_upper_bound'] and c[-1] > 0.999 + 1e-9: loi.append('biên trên mở nhưng cdf[-1] > 0.999')
        if not q['open_upper_bound'] and abs(c[-1] - 1) > 1e-9: loi.append('biên trên đóng nhưng cdf[-1] != 1')
    return loi


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--giai', default='bot-testing-area', help='1 hoặc nhiều giải, cách bằng dấu phẩy: 33121,minibench')
    a.add_argument('--post', type=int)
    a.add_argument('--gui', action='store_true')
    a.add_argument('--mo-hinh', default='claude-opus-5-5')
    a.add_argument('--toi-da', type=int, default=20)
    o = a.parse_args()
    if os.path.exists(os.path.join(GOC, '..', '..', 'DUNG.flag')):
        sys.exit('DUNG.flag ⇒ không chạy.')
    import fcntl
    khoa = open('/tmp/atk-metaculus-bot.lock', 'w')
    try:
        fcntl.flock(khoa, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit('Lượt trước còn chạy ⇒ bỏ lượt này.')
    tok = token()
    if o.gui and not tok:
        sys.exit('Không có METACULUS_TOKEN (KHO K67) ⇒ không gửi.')
    posts = [http(f'{API}/posts/{o.post}/', tok=tok)] if o.post else [x for g in o.giai.split(',') for x in cau_mo(g.strip(), tok)]
    ngay = dt.datetime.now().strftime('%Y-%m-%d')
    os.makedirs(f'{GOC}/ket-qua/{ngay}', exist_ok=True)
    print(f'[{dt.datetime.now():%Y-%m-%d %H:%M}] {len(posts)} câu mở ở {o.post or o.giai}; chế độ {"GỬI" if o.gui else "khô"}')
    for p in posts[:o.toi_da]:
        if o.gui and not o.post:  # danh sách /posts/ không trả my_forecasts (đo 13/12 23:5x) ⇒ đọc trang chi tiết
            try:
                p = http(f"{API}/posts/{p['id']}/", tok=tok)
            except Exception as e:
                print(f"LỖI đọc {p['id']}: {e}"); continue
        q = p['question']
        if o.gui and (q.get('my_forecasts') or {}).get('latest'):
            print(f"bỏ {p['id']}: đã có dự báo"); continue
        t0 = time.time()
        try:
            ra, van = hoi_nao(q, o.mo_hinh)
            pl = payload(q, ra)
            loi = kiem(q, pl)
        except Exception as e:
            print(f"LỖI {p['id']}: {e}"); continue
        bg = {'post': p['id'], 'question': q['id'], 'type': q['type'], 'title': q['title'], 'nao': ra,
              'giay': round(time.time() - t0), 'loi_kiem': loi, 'payload': pl, 'ly_do': van}
        json.dump(bg, open(f"{GOC}/ket-qua/{ngay}/{p['id']}.json", 'w'), ensure_ascii=False, indent=1)
        tom = ra.get('p') if q['type'] != 'numeric' and q['type'] != 'discrete' else {'50': ra['q'].get('50')}
        print(f"{p['id']} [{q['type']}] {q['title'][:60]} ⇒ {json.dumps(tom, ensure_ascii=False)[:120]} "
              f"({bg['giay']} s) kiểm: {loi or 'đạt'}")
        if o.gui and not loi:
            http(f'{API}/questions/forecast/', [{'question': q['id'], 'source': 'api', **pl}], tok=tok)
            http(f'{API}/comments/create/', {'text': van[-3000:], 'parent': None, 'included_forecast': True,
                                            'is_private': True, 'on_post': p['id']}, tok=tok)
            print('  đã gửi dự báo + bình luận riêng')


if __name__ == '__main__':
    main()
