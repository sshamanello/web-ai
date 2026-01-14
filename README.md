# Web AI Autonomous Agent (Playwright)

Автономный браузерный агент для выполнения многошаговых задач на реальных сайтах. Управление через локальный Web UI, наблюдение страницы — токен‑эффективное (без отправки полного DOM), с историей шагов и скриншотами.

## Основные возможности

- **Playwright (headed/headless)** с системными браузерами: Chromium, Microsoft Edge, Google Chrome.
- **Web UI** для настройки, отправки задач, просмотра логов и шагов: `assets/app.html`.
- **Token‑efficient observation**: компактный список интерактивных элементов + diff между шагами.
- **Fallback DOM**: если CDP snapshot даёт слишком мало элементов — включается DOM‑скан.
- **Tool registry**: все действия идут через `src/web_ai/tools/registry.py`.
- **Judge/Critic**: оценка прогресса/застреваний + авто‑коррекция плана.
- **AskUser / Manual checkpoint**: агент ждёт, если нужна капча/логин/2FA.
- **Security layer**: подтверждение опасных действий (оплаты/удаления/ввода чувствительных данных).
- **Step trace**: шаги и действия с результатом в UI.
- **Скриншоты** шагов и финального результата в `artifacts/screenshots`.
- **Traces / Downloads / Profiles** в `artifacts/*`.

## Быстрый старт

1) Виртуальное окружение:

```bat
python -m venv .venv && .venv\Scripts\activate
```

2) Установка зависимостей:

```bat
pip install -r requirements.txt
```

3) Установка браузеров Playwright:

```bat
playwright install
```

4) Запуск:

```bat
python scripts/run_agent.py
```

Откроется локальная страница UI.

## Где указывать API‑ключи

- **Через переменные окружения**:
  - `OPENAI_API_KEY` для OpenAI
  - `ANTHROPIC_API_KEY` для Anthropic
- **Через Web UI**: поля **OpenAI API Key** / **LLM API Key**.
  - Значения сохраняются локально в `artifacts/ui_config.json`.
  - После сохранения поля очищаются в форме.

## Web UI: что можно настроить

- **use_cache + profile_name** — кешированный профиль (cookies/localStorage) в `artifacts/profiles`.
- **browser_channel** — `msedge`, `chrome` или встроенный Chromium.
- **use_own_browser + browser_path + user_data_dir** — запуск собственного профиля.
- **cdp_url / wss_url** — подключение к уже запущенному браузеру.
- **allowed_domains / blocked_domains** — доменные ограничения.
- **headless / keep_alive / proxy** — режимы запуска.
- **use_cdp_snapshot** — CDP наблюдение (с fallback на DOM при малом числе элементов).
- **step_screenshots / judge_history** — скриншоты на шагах и финальная проверка.

## Как работает наблюдение

- Агент строит список интерактивных элементов: роль, имя, состояние, видимость, bbox.
- В контекст LLM передаются компактные снапшоты и diff‑изменения между шагами.
- Полный HTML/DOM не отправляется.

## Капча / логин / 2FA

Если обнаружены признаки капчи или логина, агент ставит выполнение на паузу. В UI появится запрос: выполните ручное действие в браузере и нажмите **«Продолжить»**.

## Артефакты

- `artifacts/screenshots` — скриншоты шагов и финального результата
- `artifacts/traces` — трейсы Playwright (если включено)
- `artifacts/downloads` — скачанные файлы
- `artifacts/profiles` — кешированные профили
- `artifacts/ui_config.json` — сохранённые настройки UI

## Известные ограничения

- LLM может ошибаться в выборе элементов на сложных страницах.
- При сильных антибот‑механизмах возможны капча/ограничения — требуется ручной ввод.
- Сайты с тяжелым SPA иногда требуют дополнительных шагов/ожиданий.

## Структура проекта

- `src/web_ai/browser/*` — браузерная сессия, наблюдение, DOM/CDP
- `src/web_ai/agent/*` — логика агента, критик, sub‑agents
- `src/web_ai/tools/*` — registry + действия
- `src/web_ai/ui/*` — локальный UI сервер
- `assets/app.html` — интерфейс Web UI
- `scripts/run_agent.py` — точка входа
