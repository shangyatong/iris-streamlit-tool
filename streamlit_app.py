import json
import os
import time

import requests
import streamlit as st


PROVIDER_CONFIGS = {
    "DeepSeek": {
        "env_key": "DEEPSEEK_API_KEY",
        "secrets_key": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "style": "openai",
        "url": "https://api.deepseek.com/chat/completions",
    },
    "OpenAI": {
        "env_key": "OPENAI_API_KEY",
        "secrets_key": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "style": "openai",
        "url": "https://api.openai.com/v1/chat/completions",
    },
    "Gemini": {
        "env_key": "GEMINI_API_KEY",
        "secrets_key": "GEMINI_API_KEY",
        "default_model": "gemini-2.0-flash",
        "style": "gemini",
        "url": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    },
}

TRANSPORT_LABELS = {
    "sea": "海运",
    "air": "空运",
    "express": "快递",
}


def get_provider_key_info(provider_name: str) -> tuple[str, str]:
    provider = PROVIDER_CONFIGS[provider_name]

    try:
        secret_value = st.secrets.get(provider["secrets_key"], "")
        if secret_value:
            return str(secret_value).strip(), "streamlit_secrets"
    except Exception:
        pass

    env_value = os.getenv(provider["env_key"], "").strip()
    if env_value:
        return env_value, "environment"

    shared_value = os.getenv("AI_API_KEY", "").strip()
    if shared_value:
        return shared_value, "environment"

    return "", "missing"


def call_model_json(
    prompt: str,
    provider_name: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.3,
) -> dict:
    provider = PROVIDER_CONFIGS[provider_name]

    def post_with_retry(url: str, *, headers: dict, payload: dict, params: dict | None = None) -> requests.Response:
        retry_delays = [1.5, 3.0, 6.0]
        last_error = None

        for attempt, delay in enumerate(retry_delays, start=1):
            response = requests.post(url, headers=headers, json=payload, params=params, timeout=60)
            if response.status_code != 429:
                response.raise_for_status()
                return response
            last_error = response
            if attempt < len(retry_delays):
                time.sleep(delay)

        if last_error is not None:
            raise ValueError(
                f"{provider_name} API 当前触发限流或配额不足（HTTP 429）。"
                "这通常表示该 key 的每分钟请求数、每日配额，或当前账号可用额度已达到上限。"
                "建议稍后重试、降低请求频率，或更换额度更高的 key。"
            )
        raise ValueError(f"{provider_name} API 请求失败。")

    if provider["style"] == "openai":
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": "You must return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
        }
        response = post_with_retry(provider["url"], headers=headers, payload=payload)
        data = response.json()
        return json.loads(data["choices"][0]["message"]["content"])

    url = provider["url"].format(model=model_name)
    headers = {"Content-Type": "application/json"}
    params = {"key": api_key}
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    response = post_with_retry(url, headers=headers, payload=payload, params=params)
    data = response.json()
    return json.loads(data["candidates"][0]["content"]["parts"][0]["text"])


def calc_volume_cbm(length_cm: float, width_cm: float, height_cm: float) -> float:
    return (length_cm * width_cm * height_cm) / 1_000_000


def air_chargeable_weight(weight: float, volume_cbm: float) -> float:
    volumetric_weight = volume_cbm * 167
    return max(weight, volumetric_weight)


def normalize_transport_price(mode: str, raw_price: float, price_basis: str, weight: float, volume_cbm: float) -> tuple[float, str]:
    basis = (price_basis or "").lower()
    total_price = raw_price
    normalized_basis = price_basis.strip()

    is_cny = any(token in basis for token in ["元", "rmb", "cny", "人民币"])
    is_per_kg = any(token in basis for token in ["/kg", "每公斤", "元/kg", "usd/kg", "kg计费"])
    is_per_cbm = any(token in basis for token in ["/cbm", "每cbm", "每方", "立方", "cbm计费"])
    is_per_ticket = any(token in basis for token in ["每票", "整票", "all-in", "total", "总价"])

    if mode == "air" and is_per_kg:
        chargeable_weight = air_chargeable_weight(weight, volume_cbm)
        total_price = raw_price * chargeable_weight
        normalized_basis = f"{price_basis}；按计费重 {chargeable_weight:.1f} kg 换算整票"
    elif mode in ("express", "air") and is_per_cbm:
        total_price = raw_price * volume_cbm
        normalized_basis = f"{price_basis}；按 {volume_cbm:.3f} CBM 换算整票"
    elif mode == "sea" and is_per_cbm:
        total_price = raw_price * volume_cbm
        normalized_basis = f"{price_basis}；按 {volume_cbm:.3f} CBM 换算整票"
    elif mode in ("sea", "air", "express") and is_per_kg:
        total_price = raw_price * weight
        normalized_basis = f"{price_basis}；按 {weight:.1f} kg 换算整票"
    elif not is_per_ticket and raw_price < 100 and mode in ("air", "express"):
        inferred_weight = air_chargeable_weight(weight, volume_cbm) if mode == "air" else weight
        total_price = raw_price * inferred_weight
        normalized_basis = f"{price_basis or '疑似单公斤报价'}；系统按 {inferred_weight:.1f} kg 自动换算整票"

    if is_cny:
        total_price = total_price / 7.2
        normalized_basis = f"{normalized_basis}；按 1 USD = 7.2 CNY 折算"

    return round(total_price, 2), normalized_basis


def size_band(weight: float, volume_cbm: float) -> str:
    if weight <= 30 and volume_cbm <= 0.15:
        return "small"
    if weight >= 200 or volume_cbm >= 1.0:
        return "large"
    return "medium"


def route_distance_band(origin: str, destination: str) -> str:
    route_text = f"{origin} {destination}".lower()
    if any(keyword in route_text for keyword in ["usa", "united states", "美国", "canada", "加拿大", "toronto", "多伦多", "vancouver", "温哥华", "europe", "欧洲", "germany", "德国", "france", "法国"]):
        return "long"
    if any(keyword in route_text for keyword in ["japan", "日本", "korea", "韩国", "singapore", "新加坡", "thailand", "泰国", "vietnam", "越南", "malaysia", "马来西亚"]):
        return "short"
    return "medium"


def transport_delay_profile(origin: str, destination: str, mode: str) -> tuple[int, str]:
    route_text = f"{origin} {destination}".lower()
    base_buffer = {"sea": 12, "air": 3, "express": 2}[mode]
    notes = []

    if mode == "sea":
        notes.append("已增加清关、港口拥堵、拆柜和末端派送缓冲")
    elif mode == "air":
        notes.append("已增加安检排仓、清关和派送缓冲")
    else:
        notes.append("已增加提货、转运、清关和派送缓冲")

    if any(keyword in route_text for keyword in ["canada", "toronto", "多伦多", "vancouver", "温哥华"]):
        base_buffer += 10 if mode == "sea" else 2
        notes.append("加拿大线路额外增加清关和内陆转运缓冲")

    if any(keyword in route_text for keyword in ["usa", "united states", "美国", "los angeles", "new york", "纽约"]):
        base_buffer += 5 if mode == "sea" else 1
        notes.append("北美线路额外增加旺季港口和派送缓冲")

    return base_buffer, "；".join(notes)


def apply_transport_buffer(origin: str, destination: str, mode: str, time_days: int, note: str) -> tuple[int, str]:
    extra_days, delay_note = transport_delay_profile(origin, destination, mode)
    merged_note = f"{note}；{delay_note}" if note else delay_note
    return time_days + extra_days, merged_note


def build_transport_prompt(mode: str, origin: str, destination: str, weight: float, volume_cbm: float) -> str:
    transport_name = TRANSPORT_LABELS[mode]
    return f"""
你是一名国际展品物流比价助手。请基于行业常识，为以下线路生成 {transport_name} 运输的候选报价。

线路信息：
- 运输方式：{transport_name}
- 始发地：{origin}
- 目的地：{destination}
- 重量：{weight} kg
- 体积：{volume_cbm:.3f} CBM

返回要求：
1. 只能返回严格 JSON，不要 Markdown，不要解释性文字。
2. 请给出 3 到 5 个候选报价。
3. 每个候选报价都要包含具体的物流公司、承运商或代理商名称。
4. time_days 必须偏保守，计入基础清关、排仓、港口拥堵和末端派送。
5. 对于体积较小、重量较轻的海运拼箱，请在 note 里提示转运环节多、丢件或破损风险更高。
6. price 优先返回整票总价（USD）。如果只能给出单价，必须在 price_basis 中明确写出是每公斤、每CBM还是每票。
7. 排序按价格从低到高。

JSON 结构：
{{
  "transport_mode": "{transport_name}",
  "overall_note": "字符串",
  "quotes": [
    {{
      "company_name": "字符串",
      "service_name": "字符串",
      "price": 123.45,
      "time_days": 12,
      "price_basis": "字符串",
      "note": "字符串"
    }}
  ]
}}
""".strip()


def request_transport_quote(
    mode: str,
    origin: str,
    destination: str,
    weight: float,
    volume_cbm: float,
    provider_name: str,
    model_name: str,
    api_key: str,
) -> dict:
    quote_data = call_model_json(
        build_transport_prompt(mode, origin, destination, weight, volume_cbm),
        provider_name=provider_name,
        model_name=model_name,
        api_key=api_key,
    )

    quotes = []
    for item in quote_data.get("quotes", [])[:5]:
        raw_price = float(item["price"])
        price_basis = str(item.get("price_basis", "")).strip()
        normalized_price, normalized_basis = normalize_transport_price(
            mode=mode,
            raw_price=raw_price,
            price_basis=price_basis,
            weight=weight,
            volume_cbm=volume_cbm,
        )
        buffered_days, buffered_note = apply_transport_buffer(
            origin=origin,
            destination=destination,
            mode=mode,
            time_days=int(item["time_days"]),
            note=str(item.get("note", "")).strip(),
        )
        quotes.append(
            {
                "company_name": str(item["company_name"]).strip(),
                "service_name": str(item["service_name"]).strip(),
                "price": normalized_price,
                "time_days": buffered_days,
                "price_basis": normalized_basis,
                "note": buffered_note,
            }
        )

    if not quotes:
        raise ValueError("未返回有效运输报价列表")

    quotes.sort(key=lambda item: (item["price"], item["time_days"]))
    extra_days, delay_note = transport_delay_profile(origin, destination, mode)
    overall_note = str(quote_data.get("overall_note", "")).strip() or "AI 估算参考，不代表物流公司的实时官方报价。"
    overall_note = f"{overall_note} 页面额外加入了约 {extra_days} 天缓冲。{delay_note}。"

    return {
        "mode": mode,
        "label": TRANSPORT_LABELS[mode],
        "overall_note": overall_note,
        "quotes": quotes,
        "best_quote": quotes[0],
    }


def evaluate_transport_mode(
    result: dict,
    weight: float,
    volume_cbm: float,
    origin: str,
    destination: str,
    cargo_profile: str,
) -> dict:
    mode = result["mode"]
    best_quote = result["best_quote"]
    cargo_size = size_band(weight, volume_cbm)
    route_band = route_distance_band(origin, destination)
    reasons = []

    if mode == "sea":
        suitability = 72
        if cargo_size == "small":
            suitability = 28
            reasons.append("货物较轻且体积较小，海运拼箱中转环节多，丢件和破损风险更高")
        elif cargo_size == "medium":
            suitability = 64
            reasons.append("中等货量走海运成本更稳，但仍需关注拼箱拆箱和港杂费")
        else:
            suitability = 94
            reasons.append("货量较大时，海运最能摊薄单票成本")
        if route_band == "long":
            suitability += 8
            reasons.append("线路较远，重货长距离运输更适合海运")
        elif route_band == "short":
            suitability -= 4
            reasons.append("近距离线路不一定需要承受海运的长时效")
        if best_quote["time_days"] > 35:
            suitability -= 15
            reasons.append("保守时效已经较长，需要预留更多到展时间")
        if cargo_profile == "高价值/易损":
            suitability -= 18
            reasons.append("高价值或易损货物不宜优先选择海运拼箱")
        elif cargo_profile == "紧急补货":
            suitability -= 30
            reasons.append("紧急补货场景下海运时效风险过高")
    elif mode == "air":
        suitability = 68
        reasons.append("空运在时效和安全性之间更均衡，适合中小件展品")
        if cargo_size == "small":
            suitability += 10
            reasons.append("小件展品走空运更稳妥")
        if weight > 300:
            suitability -= 20
            reasons.append("重量较大时，空运费用会明显抬升")
        if route_band == "long" and cargo_size == "large":
            suitability -= 8
            reasons.append("远距离重货走空运，成本通常过高")
        if cargo_profile == "高价值/易损":
            suitability += 12
            reasons.append("高价值或易损货物更适合走空运降低中转风险")
        elif cargo_profile == "紧急补货":
            suitability += 14
            reasons.append("紧急补货时空运更容易兼顾时效和成本")
    else:
        suitability = 60
        reasons.append("快递追踪和门到门能力更强，但适用范围偏小件")
        if cargo_size == "small":
            suitability += 15
            reasons.append("小件货物使用快递可减少转运节点，降低丢失风险")
        elif cargo_size == "large":
            suitability -= 42
            reasons.append("体积或重量较大时，快递费用通常不经济")
        if weight > 70:
            suitability -= 20
            reasons.append("重量偏大，快递可能产生超长超重附加费")
        if cargo_profile == "高价值/易损":
            suitability += 18
            reasons.append("高价值小件货物更适合快递或专线门到门")
        elif cargo_profile == "紧急补货":
            suitability += 16
            reasons.append("紧急补货场景下快递时效最直接")
        if route_band == "long" and cargo_size != "small":
            suitability -= 10
            reasons.append("远距离大货走快递成本和附加费压力都很高")

    price_penalty = min(best_quote["price"] / 25, 35)
    time_penalty = min(best_quote["time_days"] * 1.0, 30)
    score = round(max(0, suitability - price_penalty - time_penalty), 1)

    if cargo_size == "small" and mode == "sea":
        reasons.append("即使单价更低，也不建议仅按低价优先选择海运")

    return {
        "mode": mode,
        "label": result["label"],
        "score": score,
        "suitability": round(suitability, 1),
        "best_quote": best_quote,
        "reasons": reasons[:3],
    }


def recommend_transport(
    results: list[dict],
    weight: float,
    volume_cbm: float,
    origin: str,
    destination: str,
    cargo_profile: str,
) -> tuple[dict, list[dict]]:
    evaluations = [
        evaluate_transport_mode(result, weight, volume_cbm, origin, destination, cargo_profile)
        for result in results
    ]
    recommended = max(evaluations, key=lambda item: (item["score"], -item["best_quote"]["price"]))
    return recommended, evaluations


def build_print_prompt(
    destination_country: str,
    quantity: int,
    page_count: int,
    paper_size: str,
    paper_type: str,
    double_sided: bool,
    weight_kg: float,
    volume_cbm: float,
) -> str:
    sides = "双面" if double_sided else "单面"
    return f"""
你是一名海外展会市场物料成本分析助手。请比较“在目的国当地印刷折页”和“在中国印刷后运输到目的国展会现场”这两种方案。

任务背景：
- 目的国：{destination_country}
- 物料类型：折页/宣传册
- 数量：{quantity} 份
- 页数：{page_count} 页
- 成品尺寸：{paper_size}
- 纸张要求：{paper_type}
- 印刷方式：{sides}
- 预计总重量：{weight_kg} kg
- 预计总体积：{volume_cbm:.3f} CBM

要求：
1. 给出当地印刷 3-5 个候选报价。
2. 给出中国印刷 3-5 个候选报价。
3. 给出中国印刷后海运、空运、快递的运输成本估算。
4. shipping_quotes 和 china_total_options 的时间必须偏保守，计入清关、拥堵、排仓和派送。
5. 只能返回严格 JSON。

JSON 结构：
{{
  "overall_note": "字符串",
  "local_print_quotes": [
    {{
      "company_name": "字符串",
      "service_name": "字符串",
      "price": 100,
      "lead_days": 5,
      "note": "字符串"
    }}
  ],
  "china_print_quotes": [
    {{
      "company_name": "字符串",
      "service_name": "字符串",
      "price": 100,
      "lead_days": 5,
      "note": "字符串"
    }}
  ],
  "shipping_quotes": {{
    "sea": {{"price": 100, "time_days": 25, "note": "字符串"}},
    "air": {{"price": 220, "time_days": 7, "note": "字符串"}},
    "express": {{"price": 350, "time_days": 4, "note": "字符串"}}
  }},
  "china_total_options": [
    {{
      "route": "中国印刷+海运",
      "total_price": 200,
      "total_days": 30,
      "note": "字符串"
    }}
  ]
}}
""".strip()


def normalize_print_quotes(items: list[dict]) -> list[dict]:
    quotes = []
    for item in items[:5]:
        quotes.append(
            {
                "company_name": str(item["company_name"]).strip(),
                "service_name": str(item["service_name"]).strip(),
                "price": round(float(item["price"]), 2),
                "lead_days": int(item["lead_days"]),
                "note": str(item.get("note", "")).strip(),
            }
        )
    quotes.sort(key=lambda item: (item["price"], item["lead_days"]))
    return quotes


def evaluate_print_recommendation(
    destination_country: str,
    local_quotes: list[dict],
    china_quotes: list[dict],
    china_total_options: list[dict],
) -> dict:
    local_best = local_quotes[0]
    china_best = china_quotes[0]
    china_total_best = china_total_options[0] if china_total_options else None

    if not china_total_best:
        return {
            "recommended_option": "待人工确认",
            "reason": "未能生成中国印刷后的完整总成本，建议人工复核。",
            "suitable_when": "",
            "not_recommended_when": "",
        }

    country_text = destination_country.lower()
    prefer_china_country = any(
        keyword in country_text
        for keyword in ["usa", "united states", "美国", "canada", "加拿大", "australia", "澳大利亚"]
    )

    local_price = local_best["price"]
    local_days = local_best["lead_days"]
    china_total_price = china_total_best["total_price"]
    china_total_days = china_total_best["total_days"]
    savings = round(local_price - china_total_price, 2)

    if china_total_price + 20 < local_price:
        reason = (
            f"当地印刷最低约 ${local_price}，中国印刷最低约 ${china_best['price']}，"
            f"加上最优运输后总成本约 ${china_total_price}，便宜约 ${savings}。"
        )
        return {
            "recommended_option": "中国印刷后运输",
            "reason": reason,
            "suitable_when": "预算优先、数量较大、且有足够运输缓冲期时。",
            "not_recommended_when": "展会时间紧、必须规避清关和运输延误风险时。",
        }

    if local_price <= china_total_price or local_days + 3 < china_total_days:
        reason = (
            f"当地印刷最低约 ${local_price} / {local_days} 天，"
            f"中国印刷后最优总成本约 ${china_total_price} / {china_total_days} 天，"
            "当地印刷在成本或整体交付时效上更稳妥。"
        )
        if prefer_china_country and china_total_price < local_price:
            reason = (
                f"{destination_country} 通常属于当地印刷偏贵市场。"
                f"当前中国印刷后总成本约 ${china_total_price}，仍低于当地印刷约 ${local_price}，"
                "因此更推荐中国印刷后运输。"
            )
            return {
                "recommended_option": "中国印刷后运输",
                "reason": reason,
                "suitable_when": "预算优先、数量中大批量、且时间允许时。",
                "not_recommended_when": "展会时间紧或需要本地快速补货时。",
            }
        return {
            "recommended_option": "当地印刷",
            "reason": reason,
            "suitable_when": "交期敏感、小批量、或不希望承担跨境运输与清关风险时。",
            "not_recommended_when": "当地印刷明显高于中国印刷后总成本，且时间充足时。",
        }

    return {
        "recommended_option": "待人工确认",
        "reason": (
            f"两种方案接近：当地印刷约 ${local_price}，"
            f"中国印刷后总成本约 ${china_total_price}。建议结合交期和供应商稳定性进一步确认。"
        ),
        "suitable_when": "先做预算预估，再联系实际供应商确认时。",
        "not_recommended_when": "",
    }


def request_print_analysis(
    destination_country: str,
    quantity: int,
    page_count: int,
    paper_size: str,
    paper_type: str,
    double_sided: bool,
    weight_kg: float,
    volume_cbm: float,
    provider_name: str,
    model_name: str,
    api_key: str,
) -> dict:
    data = call_model_json(
        build_print_prompt(
            destination_country,
            quantity,
            page_count,
            paper_size,
            paper_type,
            double_sided,
            weight_kg,
            volume_cbm,
        ),
        provider_name=provider_name,
        model_name=model_name,
        api_key=api_key,
        temperature=0.25,
    )

    local_quotes = normalize_print_quotes(data.get("local_print_quotes", []))
    china_quotes = normalize_print_quotes(data.get("china_print_quotes", []))
    if not local_quotes or not china_quotes:
        raise ValueError("未返回有效印刷报价列表")

    shipping_quotes = {}
    for mode in ("sea", "air", "express"):
        item = data.get("shipping_quotes", {}).get(mode)
        if not item:
            continue
        buffered_days, buffered_note = apply_transport_buffer(
            origin="中国",
            destination=destination_country,
            mode=mode,
            time_days=int(item["time_days"]),
            note=str(item.get("note", "")).strip(),
        )
        shipping_quotes[mode] = {
            "label": TRANSPORT_LABELS[mode],
            "price": round(float(item["price"]), 2),
            "time_days": buffered_days,
            "note": buffered_note,
        }

    china_total_options = []
    base_china_days = china_quotes[0]["lead_days"]
    for mode in ("sea", "air", "express"):
        ship_item = shipping_quotes.get(mode)
        if ship_item:
            china_total_options.append(
                {
                    "route": f"中国印刷+{ship_item['label']}",
                    "total_price": round(china_quotes[0]["price"] + ship_item["price"], 2),
                    "total_days": base_china_days + ship_item["time_days"],
                    "note": f"按中国最低印刷价叠加{ship_item['label']}测算；{ship_item['note']}",
                }
            )
    china_total_options.sort(key=lambda item: (item["total_price"], item["total_days"]))

    recommendation = evaluate_print_recommendation(
        destination_country=destination_country,
        local_quotes=local_quotes,
        china_quotes=china_quotes,
        china_total_options=china_total_options,
    )

    return {
        "overall_note": (
            str(data.get("overall_note", "")).strip()
            or "AI 估算参考，不代表印厂和物流公司的实时官方报价。"
        )
        + " 页面已额外加入保守时效缓冲。",
        "local_quotes": local_quotes,
        "china_quotes": china_quotes,
        "shipping_quotes": shipping_quotes,
        "china_total_options": china_total_options,
        "recommendation": recommendation,
    }


def format_recommendation_reason(reason: str) -> str:
    import re

    formatted = reason
    formatted = re.sub(r"(?<!\*)\$(\d+(?:\.\d+)?)", r"$**\1**", formatted)
    formatted = re.sub(r"(?<![\*\d])(\d+(?:\.\d+)?)(?![\*\d])", r"**\1**", formatted)
    formatted = formatted.replace("中国印刷后运输", "<u>中国印刷后运输</u>")
    formatted = formatted.replace("当地印刷", "<u>当地印刷</u>")
    formatted = formatted.replace("待人工确认", "<u>待人工确认</u>")
    return formatted


def build_peripheral_search_prompt(
    region: str,
    country: str,
    city: str,
    material_name: str,
    quantity: int,
    logo_required: bool,
    multicolor: bool,
) -> str:
    material_meta = PERIPHERAL_MATERIALS[material_name]
    country_text = country.lower()
    is_us = any(token in country_text for token in ["usa", "united states", "美国"])
    is_hat = material_name in ("棒球帽", "鸭舌帽")
    if region == "local":
        local_example_price = round(material_meta["local_price"], 2)
        local_guidance = (
            "unitPrice 必须表示当前订单量下、包含基础成品和 Logo 定制工艺后的本地成品单价，"
            "不能返回空白帽胚、未定制半成品或不含印刷/刺绣的裸价。"
        )
        if is_us and is_hat and quantity <= 150 and logo_required:
            local_guidance += (
                "特别注意：美国洛杉矶 100 顶左右带公司 Logo 的棒球帽/鸭舌帽，本地定制单价通常是双位数美元。"
                "经济型大致约 10-14 USD/顶，标准型约 14-17 USD/顶，高端品牌约 17-25+ USD/顶。"
                "如果返回低于 9 USD/顶，通常说明误把空白帽胚价当成了定制成品价，这是不允许的。"
            )
            supplier_hint = "优先参考 DTLA Print、Garment Decor、Anthem Branding、本地帽类刺绣工厂等类型供应商。"
            local_example_price = 13.8
        else:
            supplier_hint = "优先返回本地真实定制供应商、印刷店、礼品公司或活动物料供应商。"

    if region == "china":
        return f"""
你是一名会展采购报价助手。请模拟搜索中国供应商报价，返回至少 3 家供应商。

需求：
- 采购地区：中国供应商
- 展会国家：{country}
- 展会城市：{city}
- 物料名称：{material_name}
- 采购数量：{quantity}
- Logo 定制：{"是" if logo_required else "否"}
- 多色印刷：{"是" if multicolor else "否"}

要求：
- unitPrice 必须表示中国供应商在当前订单量下的成品定制单价，不含国际运输。
- 如果是帽子、服装、袋类，请按含 Logo 后的工厂成品价返回，而不是原材料价格。
- MOQ、生产周期、样品费要与物料类型相符，避免明显过低或不现实的报价。
- 尽量返回至少 3 家在当前数量下可接单的供应商，MOQ 不要明显高于 {quantity}。

只返回严格 JSON，不要 Markdown。
JSON 结构：
{{
  "quotes": [
    {{
      "id": "字符串",
      "supplierName": "字符串",
      "country": "China",
      "unitPrice": 0.25,
      "moq": 500,
      "productionDays": 7,
      "sampleFee": 30,
      "rating": 4.8,
      "source": "Alibaba/1688/Made-in-China"
    }}
  ]
}}
"""
    return f"""
你是一名会展采购报价助手。请模拟搜索海外本地供应商报价，返回至少 3 家供应商。

需求：
- 采购地区：{country} 本地供应商
- 展会国家：{country}
- 展会城市：{city}
- 物料名称：{material_name}
- 采购数量：{quantity}
- Logo 定制：{"是" if logo_required else "否"}
- 多色印刷：{"是" if multicolor else "否"}

要求：
- {local_guidance}
- shippingCost 表示本地配送费或同城运输费，不要并入 unitPrice。
- sampleFee 为首次打样/制版/刺绣制版费；若当地商家通常免版费，也可以返回 0。
- {supplier_hint}
- 返回的供应商报价必须明显贴近 {country}{city} 本地市场，而不是中国供应商或跨境平台裸价。
- 尽量返回至少 3 家在当前数量下可接单的本地供应商，MOQ 不要明显高于 {quantity}。

只返回严格 JSON，不要 Markdown。
JSON 结构：
{{
  "quotes": [
    {{
      "id": "字符串",
      "supplierName": "字符串",
      "country": "{country}",
      "unitPrice": {local_example_price},
      "moq": 100,
      "productionDays": 6,
      "sampleFee": 40,
      "shippingCost": 35,
      "rating": 4.6,
      "source": "VistaPrint/Etsy/Local Supplier"
    }}
  ]
}}
"""


def get_peripheral_price_bounds(
    region: str,
    country: str,
    material_name: str,
    quantity: int,
    logo_required: bool,
    multicolor: bool,
) -> tuple[float, float]:
    material_meta = PERIPHERAL_MATERIALS[material_name]
    base_price = material_meta["china_price"] if region == "china" else material_meta["local_price"]
    country_text = country.lower()

    if quantity <= 100:
        qty_multiplier = 1.18 if region == "local" else 1.08
    elif quantity <= 300:
        qty_multiplier = 1.08 if region == "local" else 1.02
    elif quantity >= 3000:
        qty_multiplier = 0.88 if region == "local" else 0.82
    elif quantity >= 1000:
        qty_multiplier = 0.94 if region == "local" else 0.9
    else:
        qty_multiplier = 1.0

    customization_multiplier = 1.0
    if logo_required:
        customization_multiplier *= 1.12 if region == "local" else 1.08
    if multicolor:
        customization_multiplier *= 1.08 if region == "local" else 1.05

    benchmark = base_price * qty_multiplier * customization_multiplier
    lower = benchmark * (0.82 if region == "china" else 0.9)
    upper = benchmark * (1.45 if region == "china" else 1.55)

    is_us = any(token in country_text for token in ["usa", "united states", "美国"])
    if region == "local" and is_us and material_name == "棒球帽" and quantity <= 150 and logo_required:
        lower, upper = 10.0, 25.0
    elif region == "local" and is_us and material_name == "鸭舌帽" and quantity <= 150 and logo_required:
        lower, upper = 9.0, 22.0

    return round(lower, 2), round(upper, 2)


def get_local_procurement_tax_rate(country: str, city: str) -> float:
    route_text = f"{country} {city}".lower()
    if any(token in route_text for token in ["los angeles", "california", "美国", "usa", "united states"]):
        return 0.095
    if any(token in route_text for token in ["canada", "toronto", "vancouver", "加拿大"]):
        return 0.13
    if any(token in route_text for token in ["australia", "悉尼", "melbourne", "澳大利亚"]):
        return 0.10
    return 0.0


def build_supplier_fallback_quotes(
    region: str,
    country: str,
    material_name: str,
    quantity: int,
    price_lower: float,
    price_upper: float,
) -> list[dict]:
    material_meta = PERIPHERAL_MATERIALS[material_name]
    base_names = {
        "china": ["深圳展贸工厂", "广州礼品制造", "义乌活动物料厂"],
        "local": ["Local Promo Studio", "City Branded Supply", "Expo Merchandise Shop"],
    }[region]
    price_points = [
        round(price_lower, 2),
        round((price_lower + price_upper) / 2, 2),
        round(price_upper, 2),
    ]

    fallbacks = []
    for index, name in enumerate(base_names):
        fallbacks.append(
            {
                "id": f"{region}-fallback-{index+1}",
                "supplierName": name,
                "country": country if region == "local" else "China",
                "unitPrice": price_points[index],
                "moq": max(50, min(quantity, 100 if region == "local" else quantity)),
                "productionDays": int(material_meta["local_days"] if region == "local" else material_meta["china_days"]) + index,
                "sampleFee": 35.0 if region == "local" else 25.0,
                "shippingCost": 50.0 if region == "local" else 0.0,
                "rating": round(4.5 - index * 0.1, 1),
                "source": "AI Search Supplement",
                "rawUnitPrice": price_points[index],
                "priceFloor": price_lower,
                "priceCeiling": price_upper,
            }
        )
    return fallbacks


def choose_peripheral_transport_mode(available_days: int, total_weight: float, total_volume: float) -> str:
    if available_days < 7:
        return "express"
    if available_days < 14:
        return "air"
    if total_weight < 80 and total_volume < 0.3:
        return "air"
    return "sea"


def request_peripheral_supplier_quotes(
    region: str,
    country: str,
    city: str,
    material_name: str,
    quantity: int,
    logo_required: bool,
    multicolor: bool,
    provider_name: str,
    model_name: str,
    api_key: str,
    ) -> list[dict]:
    data = call_model_json(
        build_peripheral_search_prompt(
            region=region,
            country=country,
            city=city,
            material_name=material_name,
            quantity=quantity,
            logo_required=logo_required,
            multicolor=multicolor,
        ),
        provider_name=provider_name,
        model_name=model_name,
        api_key=api_key,
        temperature=0.2,
    )

    price_lower, price_upper = get_peripheral_price_bounds(
        region=region,
        country=country,
        material_name=material_name,
        quantity=quantity,
        logo_required=logo_required,
        multicolor=multicolor,
    )
    material_meta = PERIPHERAL_MATERIALS[material_name]

    quotes = []
    for item in data.get("quotes", [])[:5]:
        raw_unit_price = round(float(item.get("unitPrice", 0)), 2)
        normalized_unit_price = raw_unit_price
        if normalized_unit_price <= 0:
            normalized_unit_price = round((price_lower + price_upper) / 2, 2)
        elif normalized_unit_price < price_lower:
            normalized_unit_price = price_lower
        elif normalized_unit_price > price_upper * 1.6:
            normalized_unit_price = price_upper

        shipping_cost = round(float(item.get("shippingCost", 0)), 2)
        sample_fee = round(float(item.get("sampleFee", 0)), 2)

        if region == "local":
            if shipping_cost <= 0:
                shipping_cost = 35.0 if quantity < 100 else 50.0
            if material_name in ("棒球帽", "鸭舌帽") and any(token in country.lower() for token in ["usa", "united states", "美国"]):
                shipping_cost = max(shipping_cost, 50.0 if quantity >= 100 else 35.0)
                if logo_required:
                    sample_fee = max(sample_fee, 30.0)
        else:
            shipping_cost = 0.0
            if sample_fee <= 0 and logo_required:
                sample_fee = max(20.0, round(material_meta["china_price"] * 12, 2))

        quotes.append(
            {
                "id": str(item.get("id", "")).strip() or f"{region}-{len(quotes)+1}",
                "supplierName": str(item.get("supplierName", "")).strip() or f"{region.title()} Supplier {len(quotes)+1}",
                "country": str(item.get("country", country if region == "local" else "China")).strip(),
                "unitPrice": normalized_unit_price,
                "moq": int(item.get("moq", 1)),
                "productionDays": int(item.get("productionDays", 7)),
                "sampleFee": sample_fee,
                "shippingCost": shipping_cost,
                "rating": round(float(item.get("rating", 4.5)), 1),
                "source": str(item.get("source", "AI Search")).strip(),
                "rawUnitPrice": raw_unit_price,
                "priceFloor": price_lower,
                "priceCeiling": price_upper,
            }
        )

    qualifying_quotes = [item for item in quotes if item["moq"] <= quantity]
    if len(qualifying_quotes) < 3:
        for fallback in build_supplier_fallback_quotes(
            region=region,
            country=country,
            material_name=material_name,
            quantity=quantity,
            price_lower=price_lower,
            price_upper=price_upper,
        ):
            if len([item for item in quotes if item["moq"] <= quantity]) >= 3:
                break
            if not any(existing["supplierName"] == fallback["supplierName"] for existing in quotes):
                quotes.append(fallback)

    quotes.sort(key=lambda item: (item["moq"] > quantity, item["unitPrice"], item["productionDays"], -item["rating"]))
    return quotes


def estimate_peripheral_transport(mode: str, country: str, weight_kg: float, volume_cbm: float, bulky: bool, fragile: bool) -> dict:
    route_text = country.lower()
    long_route = any(keyword in route_text for keyword in ["usa", "united states", "美国", "canada", "加拿大", "australia", "澳大利亚", "germany", "德国", "france", "法国"])

    if mode == "sea":
        base_cost = max(120, volume_cbm * 165 + 85)
        total_cost = base_cost * (1.28 if long_route else 1.0)
        days = (28 if long_route else 12) + 12
        notes = ["已按海运加入清关、港口拥堵和末端派送缓冲"]
    elif mode == "air":
        chargeable_weight = max(weight_kg, volume_cbm * 167)
        total_cost = max(220, chargeable_weight * 6.2 + 95) * (1.12 if long_route else 1.0)
        days = (7 if long_route else 4) + 3
        notes = [f"按计费重 {chargeable_weight:.1f} kg 估算", "已按空运加入安检排仓和清关缓冲"]
    else:
        chargeable_weight = max(weight_kg, volume_cbm * 200)
        total_cost = max(260, chargeable_weight * 9.8 + 110) * (1.1 if long_route else 1.0)
        days = (5 if long_route else 3) + 2
        notes = [f"按计费重 {chargeable_weight:.1f} kg 估算", "已按快递加入提货、转运和清关缓冲"]

    if bulky and mode != "sea":
        total_cost *= 1.08
        notes.append("体积偏大，非海运模式成本已上调")
    if fragile:
        notes.append("易碎物料建议增加保险和缓冲包装")

    return {
        "label": {"sea": "海运", "air": "空运", "express": "快递"}[mode],
        "mode": mode,
        "costUsd": round(total_cost, 2),
        "conservativeDays": int(days),
        "notes": notes,
    }


def request_peripheral_logistics_quotes(
    country: str,
    city: str,
    total_weight: float,
    total_volume: float,
    selected_mode: str,
    provider_name: str,
    model_name: str,
    api_key: str,
) -> dict:
    destination = f"{city}, {country}".strip(", ")
    transport_result = request_transport_quote(
        mode=selected_mode,
        origin="Shenzhen, China",
        destination=destination,
        weight=total_weight,
        volume_cbm=total_volume,
        provider_name=provider_name,
        model_name=model_name,
        api_key=api_key,
    )
    return {
        "mode": selected_mode,
        "label": transport_result["label"],
        "overall_note": transport_result["overall_note"],
        "quotes": transport_result["quotes"][:3],
        "best_quote": transport_result["best_quote"],
    }


def build_peripheral_quote_result(
    country: str,
    city: str,
    material_name: str,
    quantity: int,
    logo_required: bool,
    multicolor: bool,
    available_days: int,
    china_quotes: list[dict],
    local_quotes: list[dict],
    provider_name: str,
    model_name: str,
    api_key: str,
) -> dict:
    material_meta = PERIPHERAL_MATERIALS[material_name]
    total_weight = round(material_meta["weight"] * quantity, 2)
    total_volume = round(material_meta["volume"] * quantity, 3)
    selected_mode = choose_peripheral_transport_mode(available_days, total_weight, total_volume)
    logistics_result = request_peripheral_logistics_quotes(
        country=country,
        city=city,
        total_weight=total_weight,
        total_volume=total_volume,
        selected_mode=selected_mode,
        provider_name=provider_name,
        model_name=model_name,
        api_key=api_key,
    )
    logistics_best = logistics_result["best_quote"]

    china_ranked = []
    for quote in china_quotes:
        if quote["moq"] > quantity:
            continue
        product_cost = round(quote["unitPrice"] * quantity, 2)
        customs_cost = round((product_cost + logistics_best["price"]) * 0.07, 2)
        clearance_cost = 95.0
        total_cost = round(product_cost + logistics_best["price"] + customs_cost + clearance_cost + quote["sampleFee"], 2)
        total_days = int(quote["productionDays"] + logistics_best["time_days"])
        if total_days > available_days:
            continue
        china_ranked.append({
            **quote,
            "transportLabel": logistics_result["label"],
            "transportMode": logistics_result["mode"],
            "shippingProvider": logistics_best["company_name"],
            "shippingService": logistics_best["service_name"],
            "shippingCost": logistics_best["price"],
            "transportCost": logistics_best["price"],
            "shippingDays": logistics_best["time_days"],
            "transportDays": logistics_best["time_days"],
            "shippingPriceBasis": logistics_best.get("price_basis", ""),
            "productCost": product_cost,
            "customsCost": customs_cost,
            "clearanceFee": clearance_cost,
            "clearanceCost": clearance_cost,
            "totalCost": total_cost,
            "totalDays": total_days,
            "notes": [logistics_best.get("note", ""), logistics_result.get("overall_note", "")],
        })

    local_ranked = []
    local_tax_rate = get_local_procurement_tax_rate(country, city)
    for quote in local_quotes:
        if quote["moq"] > quantity:
            continue
        product_cost = round(quote["unitPrice"] * quantity, 2)
        local_delivery = quote["shippingCost"]
        local_tax_cost = round(product_cost * local_tax_rate, 2)
        total_cost = round(product_cost + quote["sampleFee"] + local_delivery + local_tax_cost, 2)
        total_days = int(quote["productionDays"])
        if total_days > available_days:
            continue
        local_ranked.append({
            **quote,
            "productCost": product_cost,
            "shippingDays": 0,
            "transportLabel": "本地配送",
            "localDeliveryCost": local_delivery,
            "localTaxCost": local_tax_cost,
            "totalCost": total_cost,
            "totalDays": total_days,
        })

    china_ranked.sort(key=lambda item: (item["totalCost"], item["totalDays"], -item["rating"]))
    local_ranked.sort(key=lambda item: (item["totalCost"], item["totalDays"], -item["rating"]))

    best_china = china_ranked[0] if china_ranked else None
    best_local = local_ranked[0] if local_ranked else None

    recommendation = None
    if best_china and best_local:
        if best_china["totalCost"] < best_local["totalCost"]:
            recommendation = {
                "target": "中国采购更划算",
                "badge": "✅ 推荐中国采购",
                "reasons": [
                    f"中国供应商单价更低，即使加入国际物流后仍节省 USD {round(best_local['totalCost'] - best_china['totalCost'], 2):,.2f}",
                    "系统已自动筛除 MOQ 不满足和总时效不满足的供应商",
                    f"最优中国供应商为 {best_china['supplierName']}，综合成本最低",
                ],
                "risks": ["请继续确认实际关税、保险和末端派送范围。"] if best_china["totalDays"] <= available_days else ["中国方案时间较紧，需关注出货节奏。"],
            }
        else:
            recommendation = {
                "target": "海外本地采购更划算",
                "badge": "⚠ 推荐本地采购",
                "reasons": [
                    f"本地最优方案总成本更低，节省 USD {round(best_china['totalCost'] - best_local['totalCost'], 2):,.2f}",
                    "本地采购无需承担国际清关和跨境运输不确定性",
                    f"最优海外供应商为 {best_local['supplierName']}，交付更短",
                ],
                "risks": ["如果后续数量继续放大，建议重新评估中国生产+海运的成本优势。"] ,
            }
    elif best_china:
        recommendation = {
            "target": "中国采购可执行，本地方案未满足筛选条件",
            "badge": "✅ 推荐中国采购",
            "reasons": ["本地供应商未通过 MOQ 或时效筛选", f"最优中国供应商为 {best_china['supplierName']}"],
            "risks": ["建议增加更多本地供应商样本以复核判断。"] ,
        }
    elif best_local:
        recommendation = {
            "target": "本地采购可执行，中国方案未满足筛选条件",
            "badge": "⚠ 推荐本地采购",
            "reasons": ["中国供应商未通过 MOQ 或时效筛选", f"最优海外供应商为 {best_local['supplierName']}"],
            "risks": ["建议增加更多中国供应商样本以复核判断。"] ,
        }

    return {
        "chinaSuppliers": china_ranked,
        "localSuppliers": local_ranked,
        "bestChina": best_china,
        "bestLocal": best_local,
        "logisticsQuotes": logistics_result["quotes"],
        "bestLogistics": logistics_best,
        "logisticsSummary": {
            "mode": logistics_result["mode"],
            "label": logistics_result["label"],
            "overallNote": logistics_result["overall_note"],
        },
        "recommendation": recommendation,
        "meta": {
            "country": country,
            "city": city,
            "material": material_name,
            "quantity": quantity,
            "logoRequired": logo_required,
            "multicolor": multicolor,
            "availableDays": available_days,
            "weightKg": total_weight,
            "volumeCbm": total_volume,
            "chinaCount": len(china_quotes),
            "localCount": len(local_quotes),
        },
    }


PERIPHERAL_MATERIALS = {
    "定制圆珠笔": {"china_price": 0.24, "local_price": 0.78, "weight": 0.018, "volume": 0.00003, "china_days": 6, "local_days": 5, "bulky": False},
    "香片 / 香薰卡": {"china_price": 0.19, "local_price": 0.62, "weight": 0.010, "volume": 0.00002, "china_days": 7, "local_days": 6, "bulky": False},
    "棒球帽": {"china_price": 2.90, "local_price": 13.80, "weight": 0.110, "volume": 0.0018, "china_days": 10, "local_days": 8, "bulky": True},
    "鸭舌帽": {"china_price": 2.70, "local_price": 12.80, "weight": 0.100, "volume": 0.0016, "china_days": 10, "local_days": 8, "bulky": True},
    "帆布袋": {"china_price": 1.80, "local_price": 5.60, "weight": 0.170, "volume": 0.0022, "china_days": 9, "local_days": 7, "bulky": True},
    "编织袋": {"china_price": 1.15, "local_price": 3.90, "weight": 0.090, "volume": 0.0019, "china_days": 8, "local_days": 6, "bulky": True},
    "钥匙扣": {"china_price": 0.42, "local_price": 1.35, "weight": 0.028, "volume": 0.00005, "china_days": 7, "local_days": 6, "bulky": False},
    "卷尺": {"china_price": 0.95, "local_price": 2.60, "weight": 0.075, "volume": 0.00018, "china_days": 7, "local_days": 6, "bulky": False},
    "马克杯": {"china_price": 2.40, "local_price": 7.20, "weight": 0.420, "volume": 0.0012, "china_days": 9, "local_days": 7, "bulky": True},
    "冲锋衣": {"china_price": 18.00, "local_price": 42.00, "weight": 0.780, "volume": 0.0038, "china_days": 15, "local_days": 12, "bulky": True},
    "马甲": {"china_price": 8.40, "local_price": 19.00, "weight": 0.320, "volume": 0.0026, "china_days": 12, "local_days": 9, "bulky": True},
    "T恤": {"china_price": 3.80, "local_price": 11.00, "weight": 0.240, "volume": 0.0017, "china_days": 10, "local_days": 7, "bulky": True},
    "刀旗": {"china_price": 26.00, "local_price": 68.00, "weight": 1.900, "volume": 0.0140, "china_days": 9, "local_days": 7, "bulky": True},
}


def build_peripheral_recommendation(material_name: str, quantity: int, available_days: int, transport_mode: str, china_total: float, local_total: float, china_days: int, local_days: int) -> dict:
    material = PERIPHERAL_MATERIALS[material_name]
    china_score = 50
    local_score = 50
    reasons = []
    risks = []

    if china_total + 1 < local_total:
        china_score += min(25, (local_total - china_total) / 40)
        reasons.append(f"中国方案节省 USD {round(local_total - china_total):,}")
    else:
        local_score += min(25, (china_total - local_total) / 40)
        reasons.append(f"海外本地方案节省 USD {round(china_total - local_total):,}")

    if quantity > 3000 and available_days >= 25:
        china_score += 18
        reasons.append("数量较大，生产与海运更容易摊薄单件成本")
    if quantity < 200:
        local_score += 16
        reasons.append("小批量下本地采购更容易避免固定运输成本")
    if material["bulky"] and transport_mode == "空运":
        china_score -= 8
        local_score += 6
        reasons.append("该物料体积偏大，空运会显著抬高跨境成本")
    if material_name in ("棒球帽", "鸭舌帽") and transport_mode == "空运":
        china_score -= 8
        reasons.append("帽类蓬松，按体积重计费时空运成本偏高")
    if material_name in ("帆布袋", "编织袋") and transport_mode == "海运":
        china_score += 10
        reasons.append("袋类体积大，海运更能体现成本优势")
    if available_days < 7 and transport_mode == "海运":
        china_score -= 30
        local_score += 20
        risks.append("可用时间不足 7 天，海运不具备落地可行性")
    if china_days > available_days:
        china_score -= 18
        local_score += 12
        risks.append("中国方案总时效超过可用时间窗口")
    if local_days + 3 < china_days:
        local_score += 8
        reasons.append("本地方案时效更稳妥，更适合时间敏感场景")

    if china_score - local_score >= 6:
        return {
            "target": "中国定制运输更划算",
            "badge": "✅ 推荐中国生产",
            "reasons": reasons[:4],
            "risks": risks[:4],
        }
    if local_score - china_score >= 6:
        return {
            "target": "海外本地采购更划算",
            "badge": "⚠ 推荐本地采购",
            "reasons": reasons[:4],
            "risks": risks[:4],
        }
    return {
        "target": "建议进一步人工复核",
        "badge": "⚖ 建议复核",
        "reasons": reasons[:4],
        "risks": risks[:4],
    }


def inject_brand_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --fjd-bg: #0b0d12;
            --fjd-panel: #12151c;
            --fjd-panel-2: #171b23;
            --fjd-border: rgba(255,255,255,0.09);
            --fjd-text: #f3f3f1;
            --fjd-muted: #a8adb7;
            --fjd-accent: #ff4d4f;
            --fjd-accent-soft: rgba(255,77,79,0.14);
        }

        .stApp {
            background:
                radial-gradient(circle at top right, rgba(255,77,79,0.10), transparent 24%),
                linear-gradient(180deg, #0b0d12 0%, #090b10 100%);
            color: var(--fjd-text);
        }

        .block-container {
            max-width: 1280px;
            padding-top: 2.2rem;
            padding-bottom: 4rem;
        }

        h1, h2, h3 {
            letter-spacing: -0.03em;
            font-weight: 800 !important;
            color: var(--fjd-text);
        }

        h1 {
            font-size: clamp(2.8rem, 5vw, 4.6rem) !important;
            line-height: 0.96 !important;
            margin-bottom: 0.55rem !important;
        }

        h2 {
            font-size: clamp(1.75rem, 2.2vw, 2.5rem) !important;
            margin-top: 1rem !important;
        }

        p, li, label, .stCaption {
            color: var(--fjd-muted) !important;
        }

        section[data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(255,77,79,0.10) 0%, rgba(255,77,79,0.02) 18%, #11141b 18%, #11141b 100%);
            border-right: 1px solid var(--fjd-border);
        }

        .stTextInput input, .stNumberInput input, .stTextArea textarea {
            background: rgba(255,255,255,0.03) !important;
            border: 1px solid var(--fjd-border) !important;
            border-radius: 14px !important;
            color: var(--fjd-text) !important;
        }

        div[data-baseweb="select"] > div {
            background: rgba(255,255,255,0.03) !important;
            border: 1px solid var(--fjd-border) !important;
            border-radius: 14px !important;
        }

        .stButton > button {
            width: 100%;
            min-height: 54px;
            border-radius: 14px;
            border: 1px solid rgba(255,77,79,0.55);
            background: linear-gradient(180deg, #1b2029 0%, #11151d 100%);
            color: #fff;
            font-weight: 700;
            font-size: 1.02rem;
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.03);
        }

        .stButton > button:hover {
            border-color: var(--fjd-accent);
            box-shadow: 0 0 0 1px rgba(255,77,79,0.3), 0 12px 30px rgba(0,0,0,0.22);
            color: #fff;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 1.2rem;
            border-bottom: 1px solid var(--fjd-border);
        }

        .stTabs [data-baseweb="tab"] {
            color: var(--fjd-muted);
            font-weight: 700;
            padding-left: 0;
            padding-right: 0;
        }

        .stTabs [aria-selected="true"] {
            color: #fff !important;
            border-bottom: 2px solid var(--fjd-accent) !important;
        }

        div[data-testid="stDataFrame"], div[data-testid="stExpander"], div[data-testid="stForm"] {
            border-radius: 18px !important;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--fjd-border);
            background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
            overflow: hidden;
        }

        div[data-testid="stMetric"], div[data-testid="stAlert"] {
            border-radius: 18px !important;
        }

        div[data-testid="stExpander"] {
            border: 1px solid var(--fjd-border) !important;
            background: rgba(255,255,255,0.015);
        }

        div[data-testid="stMarkdownContainer"] code {
            background: var(--fjd-accent-soft);
            color: #ff8d8e;
            border-radius: 8px;
            padding: 0.15rem 0.4rem;
        }

        .fjd-hero {
            padding: 0.4rem 0 1.6rem 0;
            border-bottom: 1px solid var(--fjd-border);
            margin-bottom: 1.5rem;
        }

        .fjd-kicker {
            display: inline-block;
            margin-bottom: 0.9rem;
            color: var(--fjd-accent);
            font-weight: 800;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            font-size: 0.82rem;
        }

        .fjd-lead {
            max-width: 780px;
            font-size: 1.04rem;
            line-height: 1.75;
            color: var(--fjd-muted);
        }

        .fjd-section-label {
            color: var(--fjd-accent);
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            font-size: 0.82rem;
            margin-bottom: 0.35rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="展会成本比价工具", page_icon="📦", layout="wide")
inject_brand_styles()

st.markdown(
    """
    <div class="fjd-hero">
        <div class="fjd-kicker">FJDynamics Internal Tool</div>
        <h1>展会成本比价工具</h1>
        <div class="fjd-lead">
            支持展品运输比价，以及折页印刷“当地印刷 vs 中国印刷后运输”的参考成本分析。
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("AI 设置")
    provider_name = st.selectbox("模型平台", list(PROVIDER_CONFIGS.keys()), index=0)
    provider = PROVIDER_CONFIGS[provider_name]

    configured_api_key, api_key_source = get_provider_key_info(provider_name)
    model_name = st.text_input("模型名称", value=provider["default_model"], help="可按你的账号权限改成对应平台支持的模型名。").strip()

    if api_key_source == "streamlit_secrets":
        st.success(f"当前正在使用服务器预置的 {provider_name} API Key。")
        allow_override = st.checkbox("临时覆盖默认 API Key", value=False)
        if allow_override:
            api_key_input = st.text_input("API Key", value="", type="password").strip()
        else:
            api_key_input = configured_api_key
    elif api_key_source == "environment":
        st.success(f"当前正在使用环境变量中的 {provider_name} API Key。")
        allow_override = st.checkbox("临时覆盖默认 API Key", value=False)
        if allow_override:
            api_key_input = st.text_input("API Key", value="", type="password").strip()
        else:
            api_key_input = configured_api_key
    else:
        api_key_input = st.text_input("API Key", value="", type="password").strip()
        st.warning(f"当前未检测到 {provider_name} 的预置 API Key，需要手动输入。")

    st.caption(
        "团队共用时，建议把密钥放到服务器环境变量或 `.streamlit/secrets.toml`。"
        "DeepSeek / OpenAI / Gemini 会按所选平台分别读取对应 key。"
    )

transport_tab, print_tab, peripheral_tab = st.tabs(["展品运输比价", "折页印刷参考报价", "周边物料成本比价"])

with transport_tab:
    st.markdown('<div class="fjd-section-label">Logistics Estimate</div>', unsafe_allow_html=True)
    st.subheader("展品运输比价")
    origin = st.text_input("始发地", placeholder="例如：深圳", key="transport_origin")
    destination = st.text_input("目的地", placeholder="例如：多伦多", key="transport_destination")

    col1, col2 = st.columns(2)
    with col1:
        transport_weight = st.number_input("重量 (kg)", min_value=1.0, value=70.0, step=1.0, key="transport_weight")
    with col2:
        st.caption("体积用于避免小件货物被误判为适合海运。")

    cargo_profile = st.selectbox(
        "货物属性",
        ["普通货物", "高价值/易损", "紧急补货"],
        index=0,
        help="重货、远距离、普通货默认更偏向海运；高价值、易损、紧急补货会更偏向空运或快递。",
        key="transport_cargo_profile",
    )

    volume_input_mode = st.radio("体积输入方式", ["长宽高计算", "直接输入CBM"], horizontal=True, key="transport_volume_mode")

    if volume_input_mode == "长宽高计算":
        d1, d2, d3 = st.columns(3)
        with d1:
            length_cm = st.number_input("长 (cm)", min_value=1.0, value=60.0, step=1.0, key="transport_length")
        with d2:
            width_cm = st.number_input("宽 (cm)", min_value=1.0, value=50.0, step=1.0, key="transport_width")
        with d3:
            height_cm = st.number_input("高 (cm)", min_value=1.0, value=40.0, step=1.0, key="transport_height")
        transport_volume_cbm = calc_volume_cbm(length_cm, width_cm, height_cm)
        st.caption(f"当前体积：{transport_volume_cbm:.3f} CBM（由长宽高自动计算）")
    else:
        transport_volume_cbm = st.number_input("总体积 (CBM)", min_value=0.001, value=0.945, step=0.001, format="%.3f", key="transport_cbm_direct")
        st.caption(f"当前体积：{transport_volume_cbm:.3f} CBM（直接输入）")

    with st.expander("推荐评估标准", expanded=False):
        st.write("1. 重量和体积：重货、大体积明显偏向海运；小件轻货不优先海运。")
        st.write("2. 距离：线路越远，重货越偏向海运。")
        st.write("3. 货物属性：高价值、易损、紧急补货更偏向空运或快递。")
        st.write("4. 时效：页面默认加入延误缓冲，海运尤其保守。")
        st.write("5. 价格：价格参与比较，但不会单独推翻运输常识。")

    if st.button("获取运输报价", use_container_width=True):
        if not api_key_input:
            st.error(f"请先提供 {provider_name} API Key。")
        elif not origin.strip() or not destination.strip():
            st.error("请先填写始发地和目的地。")
        else:
            results = []
            errors = []
            with st.spinner("正在生成海运、空运、快递的候选报价..."):
                for mode in ("sea", "air", "express"):
                    try:
                        results.append(
                            request_transport_quote(
                                mode=mode,
                                origin=origin,
                                destination=destination,
                                weight=transport_weight,
                                volume_cbm=transport_volume_cbm,
                                provider_name=provider_name,
                                model_name=model_name,
                                api_key=api_key_input,
                            )
                        )
                    except (requests.RequestException, KeyError, ValueError, json.JSONDecodeError) as exc:
                        errors.append(f"{TRANSPORT_LABELS[mode]}报价获取失败：{exc}")

            for result in results:
                with st.container(border=True):
                    best_quote = result["best_quote"]
                    st.subheader(result["label"])
                    st.write(
                        f"最低参考价：`${best_quote['price']}` | "
                        f"保守参考时效：`{best_quote['time_days']}` 天 | "
                        f"候选数：`{len(result['quotes'])}`"
                    )
                    st.caption(result["overall_note"])
                    st.dataframe(
                        [
                            {
                                "物流公司": item["company_name"],
                                "服务": item["service_name"],
                                "价格(USD)": item["price"],
                                "时效(天)": item["time_days"],
                                "计费说明": item["price_basis"],
                                "备注": item["note"],
                            }
                            for item in result["quotes"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

            if results:
                recommended, evaluations = recommend_transport(
                    results,
                    transport_weight,
                    transport_volume_cbm,
                    origin,
                    destination,
                    cargo_profile,
                )
                st.subheader("综合评估")
                st.dataframe(
                    [
                        {
                            "运输方式": item["label"],
                            "综合分": item["score"],
                            "适配度": item["suitability"],
                            "最低参考价(USD)": item["best_quote"]["price"],
                            "参考时效(天)": item["best_quote"]["time_days"],
                            "推荐理由": "；".join(item["reasons"]),
                        }
                        for item in sorted(evaluations, key=lambda x: x["score"], reverse=True)
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                st.success(
                    f"推荐方式：{recommended['label']}。当前货物约 {transport_weight:.0f} kg / "
                    f"{transport_volume_cbm:.3f} CBM，货物属性为“{cargo_profile}”，综合分 {recommended['score']}，"
                    f"优先原因：{'；'.join(recommended['reasons'])}。"
                )
                st.info("页面展示的是 AI 基于常见物流公司和行业经验整理的参考候选，不是物流公司的实时在线报价。")

            for error in errors:
                st.warning(error)

with print_tab:
    st.markdown('<div class="fjd-section-label">Printing Estimate</div>', unsafe_allow_html=True)
    st.subheader("折页印刷参考报价")
    st.caption("用于比较“海外当地印刷”和“国内印刷后运输到展会现场”哪个更省。")

    dest_country = st.text_input("展会所在国家", placeholder="例如：美国", key="print_country")

    p1, p2, p3 = st.columns(3)
    with p1:
        quantity = st.number_input("印刷数量", min_value=100, value=2000, step=100, key="print_quantity")
    with p2:
        page_count = st.number_input("页数", min_value=2, value=6, step=2, key="print_pages")
    with p3:
        paper_size = st.text_input("成品尺寸", value="DL", placeholder="例如：DL、A4、210x210mm、99x210mm", key="print_size")

    p4, p5 = st.columns(2)
    with p4:
        paper_type = st.selectbox("纸张", ["157g铜版纸", "200g铜版纸", "128g哑粉纸", "250g铜版纸"], index=0, key="print_paper")
    with p5:
        double_sided = st.toggle("双面印刷", value=True, key="print_double")

    print_weight = st.number_input("预计总重量 (kg)", min_value=1.0, value=35.0, step=1.0, key="print_weight")
    print_volume_mode = st.radio("包装体积输入方式", ["长宽高计算", "直接输入CBM"], horizontal=True, key="print_volume_mode")

    if print_volume_mode == "长宽高计算":
        p7, p8, p9 = st.columns(3)
        with p7:
            print_length = st.number_input("包装长 (cm)", min_value=1.0, value=45.0, step=1.0, key="print_length")
        with p8:
            print_width = st.number_input("包装宽 (cm)", min_value=1.0, value=35.0, step=1.0, key="print_width")
        with p9:
            print_height = st.number_input("包装高 (cm)", min_value=1.0, value=25.0, step=1.0, key="print_height")
        print_volume_cbm = calc_volume_cbm(print_length, print_width, print_height)
        st.caption(f"预计运输体积：{print_volume_cbm:.3f} CBM（由长宽高自动计算）")
    else:
        print_volume_cbm = st.number_input("包装总体积 (CBM)", min_value=0.001, value=0.039, step=0.001, format="%.3f", key="print_cbm_direct")
        st.caption(f"预计运输体积：{print_volume_cbm:.3f} CBM（直接输入）")

    with st.expander("分析逻辑", expanded=False):
        st.write("1. 先估算当地印刷 3-5 个候选报价。")
        st.write("2. 再估算中国印刷 3-5 个候选报价。")
        st.write("3. 把中国最低印刷价叠加海运、空运、快递，形成总成本。")
        st.write("4. 页面会额外加入保守运输缓冲天数。")

    if st.button("获取折页印刷参考报价", use_container_width=True):
        if not api_key_input:
            st.error(f"请先提供 {provider_name} API Key。")
        elif not dest_country.strip():
            st.error("请先填写展会所在国家。")
        else:
            try:
                with st.spinner("正在生成当地印刷、中国印刷和运输总成本分析..."):
                    analysis = request_print_analysis(
                        destination_country=dest_country,
                        quantity=int(quantity),
                        page_count=int(page_count),
                        paper_size=paper_size,
                        paper_type=paper_type,
                        double_sided=double_sided,
                        weight_kg=print_weight,
                        volume_cbm=print_volume_cbm,
                        provider_name=provider_name,
                        model_name=model_name,
                        api_key=api_key_input,
                    )

                st.info(analysis["overall_note"])
                left, right = st.columns(2)

                with left:
                    st.markdown("### 当地印刷候选报价")
                    st.dataframe(
                        [
                            {
                                "印厂": item["company_name"],
                                "服务": item["service_name"],
                                "价格(USD)": item["price"],
                                "交期(天)": item["lead_days"],
                                "备注": item["note"],
                            }
                            for item in analysis["local_quotes"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

                with right:
                    st.markdown("### 中国印刷候选报价")
                    st.dataframe(
                        [
                            {
                                "印厂": item["company_name"],
                                "服务": item["service_name"],
                                "价格(USD)": item["price"],
                                "交期(天)": item["lead_days"],
                                "备注": item["note"],
                            }
                            for item in analysis["china_quotes"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )

                st.markdown("### 中国印刷后的运输成本")
                st.dataframe(
                    [
                        {
                            "运输方式": item["label"],
                            "运费(USD)": item["price"],
                            "运输天数": item["time_days"],
                            "备注": item["note"],
                        }
                        for item in analysis["shipping_quotes"].values()
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown("### 中国印刷到展会现场总成本")
                st.dataframe(
                    [
                        {
                            "方案": item["route"],
                            "总成本(USD)": item["total_price"],
                            "总天数": item["total_days"],
                            "备注": item["note"],
                        }
                        for item in analysis["china_total_options"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

                recommendation = analysis["recommendation"]
                st.markdown(
                    f"""
                    <div style="background: linear-gradient(180deg, rgba(19,77,45,0.95), rgba(17,68,41,0.95)); border: 1px solid rgba(82,185,116,0.20); border-radius: 18px; padding: 18px 22px; margin-top: 10px; margin-bottom: 14px;">
                        <div style="font-size: 1.06rem; line-height: 1.7; color: #ffffff; margin-bottom: 8px;">
                            <strong>推荐方案：</strong> <u>{recommendation['recommended_option']}</u>
                        </div>
                        <div style="font-size: 1.02rem; line-height: 1.8; color: #eef7ee;">
                            {format_recommendation_reason(recommendation['reason'])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if recommendation["suitable_when"]:
                    st.write(f"适合情况：{recommendation['suitable_when']}")
                if recommendation["not_recommended_when"]:
                    st.write(f"不推荐情况：{recommendation['not_recommended_when']}")

            except (requests.RequestException, KeyError, ValueError, json.JSONDecodeError) as exc:
                st.error(f"折页印刷分析获取失败：{exc}")

with peripheral_tab:
    st.markdown('<div class="fjd-section-label">Peripheral Estimate</div>', unsafe_allow_html=True)
    st.subheader("周边物料成本比价")
    st.caption("先输入采购需求，再由系统自动搜索中国供应商和海外本地供应商报价，并自动联动物流成本做综合比价。")

    base_left, base_right = st.columns(2)
    with base_left:
        peripheral_country = st.text_input("展会国家", placeholder="例如：美国", key="peripheral_country")
    with base_right:
        peripheral_city = st.text_input("展会城市", placeholder="例如：Las Vegas", key="peripheral_city")

    demand_left, demand_right = st.columns(2)
    with demand_left:
        peripheral_material = st.selectbox("物料名称", list(PERIPHERAL_MATERIALS.keys()), key="peripheral_material")
    with demand_right:
        peripheral_qty = st.number_input("采购数量", min_value=1, value=500, step=100, key="peripheral_qty")

    option_left, option_mid, option_right = st.columns(3)
    with option_left:
        peripheral_logo = st.toggle("需要 Logo 定制", value=True, key="peripheral_logo")
    with option_mid:
        peripheral_multicolor = st.toggle("多色印刷", value=False, key="peripheral_multicolor")
    with option_right:
        peripheral_available_days = st.number_input("可接受总时效（天）", min_value=1, value=35, step=1, key="peripheral_available_days")

    with st.expander("搜索逻辑", expanded=False):
        st.write("1. 系统会先自动搜索至少 3 家中国供应商报价。")
        st.write("2. 系统会再自动搜索至少 3 家展会所在国家或城市的本地供应商报价。")
        st.write("3. 中国供应商只需返回单价、MOQ、生产周期等基础信息，系统会自动调用物流规则估算国际运费。")
        st.write("4. 系统会自动过滤 MOQ 不满足或总时效不满足的供应商，并按总成本、总时效、评分排序。")

    if st.button("智能搜索供应商报价", use_container_width=True):
        if not api_key_input:
            st.error(f"请先提供 {provider_name} API Key。")
        elif not peripheral_country.strip() or not peripheral_city.strip():
            st.error("请先填写展会国家和展会城市。")
        else:
            try:
                with st.status("正在搜索供应商报价...", expanded=True) as status:
                    st.write("正在搜索中国供应商...")
                    china_quotes = request_peripheral_supplier_quotes(
                        region="china",
                        country=peripheral_country.strip(),
                        city=peripheral_city.strip(),
                        material_name=peripheral_material,
                        quantity=int(peripheral_qty),
                        logo_required=peripheral_logo,
                        multicolor=peripheral_multicolor,
                        provider_name=provider_name,
                        model_name=model_name,
                        api_key=api_key_input,
                    )
                    time.sleep(0.35)

                    st.write(f"正在搜索{peripheral_country.strip()}本地供应商...")
                    local_quotes = request_peripheral_supplier_quotes(
                        region="local",
                        country=peripheral_country.strip(),
                        city=peripheral_city.strip(),
                        material_name=peripheral_material,
                        quantity=int(peripheral_qty),
                        logo_required=peripheral_logo,
                        multicolor=peripheral_multicolor,
                        provider_name=provider_name,
                        model_name=model_name,
                        api_key=api_key_input,
                    )
                    time.sleep(0.35)

                    st.write("正在计算物流成本并筛选最优方案...")
                    peripheral_result = build_peripheral_quote_result(
                        country=peripheral_country.strip(),
                        city=peripheral_city.strip(),
                        material_name=peripheral_material,
                        quantity=int(peripheral_qty),
                        logo_required=peripheral_logo,
                        multicolor=peripheral_multicolor,
                        available_days=int(peripheral_available_days),
                        china_quotes=china_quotes,
                        local_quotes=local_quotes,
                        provider_name=provider_name,
                        model_name=model_name,
                        api_key=api_key_input,
                    )
                    st.session_state["peripheral_quote_result"] = peripheral_result
                    time.sleep(0.2)
                    status.update(label="供应商报价搜索完成", state="complete")
            except (requests.RequestException, KeyError, ValueError, json.JSONDecodeError) as exc:
                st.session_state.pop("peripheral_quote_result", None)
                st.error(f"周边物料报价搜索失败：{exc}")

    peripheral_result = st.session_state.get("peripheral_quote_result")

    if peripheral_result:
        china_suppliers = peripheral_result.get("chinaSuppliers", [])
        local_suppliers = peripheral_result.get("localSuppliers", [])
        best_china = peripheral_result.get("bestChina")
        best_local = peripheral_result.get("bestLocal")
        logistics_quotes = peripheral_result.get("logisticsQuotes", [])
        best_logistics = peripheral_result.get("bestLogistics")
        logistics_summary = peripheral_result.get("logisticsSummary", {})
        recommendation = peripheral_result.get("recommendation", {})
        meta = peripheral_result.get("meta", {})

        supplier_left, supplier_right = st.columns(2)
        with supplier_left:
            st.markdown("### 中国供应商列表")
            if china_suppliers:
                st.dataframe(
                    [
                        {
                            "供应商": item["supplierName"],
                            "单价(USD)": item["unitPrice"],
                            "MOQ": item["moq"],
                            "生产(天)": item["productionDays"],
                            "运输方式": item["transportLabel"],
                            "运输(天)": item["shippingDays"],
                            "总成本(USD)": item["totalCost"],
                            "评分": item["rating"],
                            "来源": item["source"],
                        }
                        for item in china_suppliers
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("当前没有满足 MOQ 和总时效条件的中国供应商。")

        with supplier_right:
            st.markdown("### 海外本地供应商列表")
            if local_suppliers:
                st.dataframe(
                    [
                        {
                            "供应商": item["supplierName"],
                            "单价(USD)": item["unitPrice"],
                            "MOQ": item["moq"],
                            "生产(天)": item["productionDays"],
                            "配送费(USD)": item["shippingCost"],
                            "总成本(USD)": item["totalCost"],
                            "评分": item["rating"],
                            "来源": item["source"],
                        }
                        for item in local_suppliers
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("当前没有满足 MOQ 和总时效条件的海外本地供应商。")

        st.markdown("### 国际物流候选列表")
        if logistics_quotes:
            st.dataframe(
                [
                    {
                        "物流公司": item["company_name"],
                        "服务": item["service_name"],
                        "运输方式": logistics_summary.get("label", "--"),
                        "价格(USD)": item["price"],
                        "运输(天)": item["time_days"],
                        "计费说明": item.get("price_basis", ""),
                    }
                    for item in logistics_quotes
                ],
                use_container_width=True,
                hide_index=True,
            )
            if logistics_summary.get("overallNote"):
                st.caption(logistics_summary["overallNote"])
        else:
            st.info("当前没有可用的国际物流候选报价。")

        compare_left, compare_right = st.columns(2)
        with compare_left:
            st.markdown("### 中国最优方案")
            if best_china:
                st.dataframe(
                    [
                        {"项目": "供应商", "数值": best_china["supplierName"]},
                        {"项目": "产品成本(USD)", "数值": best_china["productCost"]},
                        {"项目": "国际物流(USD)", "数值": best_china["shippingCost"]},
                        {"项目": "物流公司", "数值": best_china.get("shippingProvider", "--")},
                        {"项目": "税费(USD)", "数值": best_china["customsCost"]},
                        {"项目": "清关费(USD)", "数值": best_china["clearanceFee"]},
                        {"项目": "总成本(USD)", "数值": best_china["totalCost"]},
                        {"项目": "总时效(天)", "数值": best_china["totalDays"]},
                        {"项目": "运输方式", "数值": best_china["transportLabel"]},
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("当前没有可参与最终比价的中国方案。")

        with compare_right:
            st.markdown("### 海外最优方案")
            if best_local:
                st.dataframe(
                    [
                        {"项目": "供应商", "数值": best_local["supplierName"]},
                        {"项目": "产品成本(USD)", "数值": best_local["productCost"]},
                        {"项目": "打样费(USD)", "数值": best_local["sampleFee"]},
                        {"项目": "本地配送(USD)", "数值": best_local["shippingCost"]},
                        {"项目": "本地税费(USD)", "数值": best_local.get("localTaxCost", 0)},
                        {"项目": "总成本(USD)", "数值": best_local["totalCost"]},
                        {"项目": "总时效(天)", "数值": best_local["totalDays"]},
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("当前没有可参与最终比价的海外本地方案。")

        st.markdown("### 推荐结果")
        if best_china and best_local:
            cost_gap = abs(best_local["totalCost"] - best_china["totalCost"])
            if recommendation.get("target") == "中国采购":
                savings_line = f"中国方案预计节省 USD {cost_gap:,.2f}"
            elif recommendation.get("target") == "海外本地采购":
                savings_line = f"海外本地方案预计节省 USD {cost_gap:,.2f}"
            else:
                savings_line = "两种方案总成本接近，建议人工复核。"
        else:
            savings_line = "仅一侧存在有效供应商方案，系统已按可执行性推荐。"

        st.markdown(
            f"""
            <div style="background: linear-gradient(180deg, rgba(19,77,45,0.95), rgba(17,68,41,0.95)); border: 1px solid rgba(82,185,116,0.20); border-radius: 18px; padding: 18px 22px; margin-top: 10px; margin-bottom: 14px;">
                <div style="font-size: 1.08rem; line-height: 1.7; color: #ffffff; margin-bottom: 8px;">
                    <strong>推荐：</strong> <u>{recommendation.get("target", "待人工确认")}</u>
                </div>
                <div style="font-size: 1.02rem; line-height: 1.8; color: #eef7ee; margin-bottom: 8px;">
                    <strong>{recommendation.get("badge", "信息不足")}</strong> · {savings_line}
                </div>
                <div style="font-size: 0.98rem; line-height: 1.8; color: #dceadf;">
                    {'；'.join(recommendation.get("reasons", [])) if recommendation.get("reasons") else '当前可用信息有限，建议继续补充供应商报价或人工复核。'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if recommendation.get("risks"):
            st.warning("风险提示：" + "；".join(recommendation["risks"]))

        if meta:
            st.info(
                f"本次共检索到中国供应商 {meta.get('chinaCount', 0)} 家、海外本地供应商 {meta.get('localCount', 0)} 家；"
                f"满足条件后保留中国方案 {len(china_suppliers)} 家、海外方案 {len(local_suppliers)} 家。"
            )
