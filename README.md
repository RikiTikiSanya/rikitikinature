# rikitikinature

Telegram-бот, который присылает свежие научные статьи и новости по темам: эволюция, антропогенез, герпетология, муравьи, поведенческая биология, биоастрономия, археология.

Как это работает: GitHub Actions каждые ~10 минут запускает `feed.py`. Он отвечает на кнопки и сообщения в боте, а раз в 6 часов ищет новые публикации (OpenAlex, bioRxiv, arXiv, RSS-ленты ScienceDaily и Phys.org) и отправляет карточки.

Файлы:
- `feed.py` - сам бот (редактировать не нужно)
- `config.json` - темы, ключевые слова, список журналов, ленты новостей
- `.github/workflows/feed.yml` - расписание
- `state.json`, `items.json` - память бота (создаются сами)

Секреты (Settings -> Secrets and variables -> Actions): `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `GEMINI_API_KEY`, `OPENALEX_API_KEY`.
