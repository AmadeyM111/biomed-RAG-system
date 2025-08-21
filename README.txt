RAG System for Biomedical Question Answering

  📋 Описание

  Этот Jupyter notebook реализует систему RAG
  (Retrieval-Augmented Generation) для ответов на
  биомедицинские вопросы, используя:
  - LLM: DeepSeek-R1-Distill-Llama-8B с 4-битной квантизацией
  - Embeddings: sentence-transformers/all-mpnet-base-v2
  - Vector DB: Qdrant (in-memory)
  - Dataset: enelpol/rag-mini-bioasq (40,181 медицинских
  документов)

  🚀 Быстрый старт

  Требования

  - Python 3.8+
  - CUDA 11.8+
  - Docker (опционально)

  🐳 Установка через Docker (рекомендуется)

  1. Клонировать репозиторий:
  git clone <repository-url>
  cd rag_bioaskV1

  2. Собрать Docker образ:
  docker build -t rag-bioask .

  3. Запустить контейнер:
  docker run -p 8888:8888 --gpus all rag-bioask

  4. Открыть Jupyter в браузере:
  http://localhost:8888

  📦 Локальная установка

  Установка зависимостей

  pip install -r requirements.txt

  Или отдельными командами:

  !pip install torch torchvision torchaudio --extra-index-url
   https://download.pytorch.org/whl/cu118
  !pip install transformers==4.52.4
  sentence-transformers==4.1.0
  !pip install langchain==0.3.26 langchain-huggingface
  langchain-qdrant
  !pip install bitsandbytes==0.46.0 qdrant-client datasets

  📁 Структура проекта

  RAG_notebook.ipynb
  ├── 1. Настройка окружения
  ├── 2. Загрузка и квантизация LLM
  ├── 3. Подготовка данных
  ├── 4. Создание векторной базы
  ├── 5. Сборка RAG pipeline
  ├── 6. Тестирование системы
  └── 7. Оценка производительности

  🔧 Основные компоненты

  1. Модель и квантизация

  MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_use_double_quant=True,
      bnb_4bit_compute_dtype=torch.float16
  )

  2. Векторная база данных

  # Создание embeddings
  embeddings = SentenceTransformer("sentence-transformers/all
  -mpnet-base-v2")
  vectors = embeddings.encode(texts, batch_size=64)

  # Qdrant setup
  client = QdrantClient(":memory:")
  collection_name = "bioasq_rag"

  3. RAG Pipeline

  qa_chain = RetrievalQA.from_chain_type(
      llm=llm,
      chain_type="stuff",
      retriever=retriever,
      return_source_documents=True
  )

  📊 Результаты производительности

  Метрики оценки

  - Hit Rate@3: 1.000 (8/8) - все релевантные документы
  найдены
  - F1 Score: 1.000 (5/5) - все yes/no вопросы отвечены
  корректно
  - Общая оценка: 1.000

  Тестовые вопросы

  - ✅ "What are the main symptoms of diabetes?"
  - ✅ "Does diabetes cause kidney problems?"
  - ✅ "Is hypoglycemia dangerous?"
  - ✅ "Can diabetes affect the skin?"
  - ✅ "Is type 1 diabetes insulin-dependent?"

  🛠️ Конфигурация генерации

  gen_cfg.max_new_tokens = 100
  gen_cfg.temperature = 0.05
  gen_cfg.repetition_penalty = 1.4
  gen_cfg.do_sample = False

  📈 Производительность

  - Время создания векторов: ~16 минут (T4 GPU)
  - Скорость ответов: ~15 сек/вопрос
  - Память GPU: ~6GB (с квантизацией)

  🔍 Функции оценки

  Retrieval оценка (Hit Rate@k)

  def evaluate_retrieval(retrieved_docs, gold_keywords, k=3):
      # Проверяет попадание релевантных документов в топ-k

  Answer оценка (F1 для yes/no)

  def evaluate_answer_f1(predicted, expected_answer):
      # Оценивает точность yes/no ответов

  🚨 Устранение неполадок

  Ошибки CUDA

  !pip install torch --upgrade --index-url
  https://download.pytorch.org/whl/cu118

  Проблемы с памятью

  - Уменьшите batch_size до 32
  - Используйте max_new_tokens=50

  Пустые источники

  vectordb = QdrantVectorStore(
      client=client,
      collection_name=collection_name,
      embedding=langchain_embeddings,
      content_payload_key="text"  # Важно указать!
  )

  📚 Пример использования

  # Задать вопрос системе
  question = "What are the symptoms of diabetes?"
  result = qa_chain({"query": question})

  # Получить чистый ответ
  clean_answer = strip_cot(result["result"])
  print("Answer:", clean_answer)

  # Посмотреть источники
  for doc in result["source_documents"][:3]:
      print(f"Source: {doc.page_content[:200]}...")

  🎯 Возможности расширения

  - Добавить больше медицинских датасетов
  - Реализовать переранжирование документов
  - Интегрировать с медицинскими онтологиями
  - Добавить мультиязычную поддержку

  📝 Лицензия

  Этот проект использует модели и данные под соответствующими
   лицензиями.

  🤝 Вклад

  Приветствуются улучшения и предложения через Issues и Pull
  Requests.

  ---Автор: Суриков Антон Дата: 2025-01-18Версия: 1.0