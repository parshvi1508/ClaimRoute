import { type FormEvent, useState } from "react";
import type { VerifyRequest } from "../lib/types";

interface Props {
  onSubmit: (req: VerifyRequest) => void;
  loading: boolean;
}

export function VerifyForm({ onSubmit, loading }: Props) {
  const [context, setContext] = useState("");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    if (!context.trim() || !question.trim() || !answer.trim()) return;
    onSubmit({ context, question, answer });
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      <div>
        <label className="mb-1 block text-sm font-medium text-gray-700">Context</label>
        <textarea
          className="w-full rounded-lg border border-gray-300 p-3 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500"
          rows={6}
          placeholder="Paste the source context here..."
          value={context}
          onChange={(e) => setContext(e.target.value)}
        />
      </div>
      <div>
        <label className="mb-1 block text-sm font-medium text-gray-700">Question</label>
        <input
          type="text"
          className="w-full rounded-lg border border-gray-300 p-3 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500"
          placeholder="What was the question?"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
        />
      </div>
      <div>
        <label className="mb-1 block text-sm font-medium text-gray-700">Answer</label>
        <textarea
          className="w-full rounded-lg border border-gray-300 p-3 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500"
          rows={4}
          placeholder="The generated answer to verify..."
          value={answer}
          onChange={(e) => setAnswer(e.target.value)}
        />
      </div>
      <button
        type="submit"
        disabled={loading || !context.trim() || !question.trim() || !answer.trim()}
        className="w-full rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
      >
        {loading ? "Verifying..." : "Verify Answer"}
      </button>
    </form>
  );
}
