/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

const NOTEBOOKS = [
  {
    file: 'notebooks/01_data_preprocessing_and_eda.ipynb',
    title: '01 — Data Preprocessing, Leakage Audit & 3-Author Gita Ingestion',
  },
  {
    file: 'notebooks/02_baseline_training_and_benchmarking.ipynb',
    title: '02 — Multi-Label Training (BERT, RoBERTa, DeBERTa, SBERT) & Benchmarks',
  },
  {
    file: 'notebooks/03_mindfulness_index_explainability_and_gita_eval.ipynb',
    title: '03 — Mindfulness Index, Attention + SHAP Explainability & Gita Evaluation',
  },
];

export default function App() {
  return (
    <main className="min-h-screen bg-stone-50 text-stone-900 px-6 py-16">
      <div className="mx-auto max-w-2xl space-y-6">
        <div className="space-y-2">
          <p className="text-xs font-mono uppercase tracking-widest text-stone-500">
            Python Notebook Workspace
          </p>
          <h1 className="text-2xl font-semibold tracking-tight">
            Bhagavad Gita Mindfulness NLP Pipeline
          </h1>
          <p className="text-sm text-stone-600 leading-relaxed">
            This workspace is currently configured in notebook-only exploration mode. Open the
            Jupyter notebooks under <code className="font-mono text-stone-800">/notebooks/</code>{' '}
            to run data validation, RTX 2050 multi-label training, and explainability analyses.
          </p>
        </div>

        <ul className="divide-y divide-stone-200 border border-stone-200 bg-white">
          {NOTEBOOKS.map((nb) => (
            <li key={nb.file} className="px-4 py-3">
              <div className="text-sm font-medium text-stone-900">{nb.title}</div>
              <div className="text-xs font-mono text-stone-500 mt-0.5">{nb.file}</div>
            </li>
          ))}
        </ul>

        <p className="text-xs text-stone-500 font-mono">
          Dataset path (.env): python_app/files/demofile.csv · Dependencies:
          notebooks/requirements.txt &amp; python_app/requirements.txt
        </p>
      </div>
    </main>
  );
}
