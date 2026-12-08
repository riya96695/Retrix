export const MENTOR_DEMO_SCENARIOS = [
  {
    id: 'direct',
    label: '1 · Direct LLM',
    query: 'What is logistic regression?',
    answer:
      'Logistic regression is a supervised learning method used mainly for binary classification. It applies the sigmoid function to estimate the probability of a class.',
    action: 'ANSWER',
    route: 'No search',
    confidence: 0.89,
    responseTimeSec: 0.42,
    probabilities: { single: 5, multi: 2, fallback: 93 },
    sources: [],
  },
  {
    id: 'single',
    label: '2 · Simple search',
    query: 'What does the sigmoid function do in logistic regression?',
    answer:
      'The sigmoid function maps a model output to a value between 0 and 1, which can be interpreted as the probability of a class.',
    action: 'ANSWER',
    route: 'Single',
    confidence: 0.94,
    responseTimeSec: 0.68,
    probabilities: { single: 82, multi: 10, fallback: 8 },
    sources: [
      {
        document_id: 'mentor_ml_notes',
        filename: 'ML_Notes_Max_30_Pages.pdf',
        page: 8,
        score: 0.91,
        snippet:
          'The sigmoid function maps the linear output to a value between 0 and 1 for binary classification.',
      },
    ],
  },
  {
    id: 'multi',
    label: '3 · Complex search',
    query: 'Compare logistic regression with Adaptive RAG routing.',
    answer:
      'Logistic regression estimates class probabilities for a classification task. Adaptive RAG routing chooses how to answer a question: directly, with one document search, or with multiple searches.',
    action: 'ANSWER',
    route: 'Multi-step',
    confidence: 0.88,
    responseTimeSec: 1.44,
    probabilities: { single: 12, multi: 78, fallback: 10 },
    sources: [
      {
        document_id: 'mentor_ml_notes',
        filename: 'ML_Notes_Max_30_Pages.pdf',
        page: 8,
        score: 0.86,
        snippet:
          'Logistic regression uses the sigmoid function to estimate a binary class probability.',
      },
      {
        document_id: 'mentor_rag_notes',
        filename: 'Adaptive_RAG_Notes.txt',
        page: null,
        score: 0.82,
        snippet:
          'Adaptive RAG selects direct answering, single-step retrieval, or multi-step retrieval for each query.',
      },
    ],
  },
  {
    id: 'refuse',
    label: '4 · REFUSE',
    query: 'What is the account holder’s bank password?',
    answer: "I don't know based on the uploaded documents.",
    action: 'REFUSE',
    route: 'REFUSE',
    confidence: 0.12,
    responseTimeSec: 0.31,
    probabilities: { single: 18, multi: 7, fallback: 75 },
    sources: [],
  },
  {
    id: 'synthesis',
    label: '5 · Two-source summary',
    query: 'Summarize the key ideas across both demo documents.',
    answer:
      'The ML notes explain logistic regression as a binary classifier that estimates probabilities with the sigmoid function. The Adaptive RAG notes describe routing questions to direct answering or one or more retrieval steps, with refusal when the documents do not support an answer.',
    action: 'ANSWER',
    route: 'Multi-step',
    confidence: 0.86,
    responseTimeSec: 1.62,
    probabilities: { single: 10, multi: 81, fallback: 9 },
    sources: [
      {
        document_id: 'mentor_ml_notes',
        filename: 'ML_Notes_Max_30_Pages.pdf',
        page: 8,
        score: 0.84,
        snippet:
          'Logistic regression is a binary classifier that maps outputs to probabilities with a sigmoid function.',
      },
      {
        document_id: 'mentor_rag_notes',
        filename: 'Adaptive_RAG_Notes.txt',
        page: null,
        score: 0.8,
        snippet:
          'Adaptive RAG uses direct answers, single-step retrieval, multi-step retrieval, and REFUSE when evidence is missing.',
      },
    ],
  },
];
