import { Header } from "./components/Header";
import { ResultPanel } from "./components/ResultPanel";
import { VerifyForm } from "./components/VerifyForm";
import { useVerify } from "./hooks/useVerify";

export default function App() {
  const { data, loading, error, run } = useVerify();

  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main className="mx-auto grid w-full max-w-7xl flex-1 gap-6 p-6 lg:grid-cols-2">
        <div>
          <h2 className="mb-4 text-sm font-semibold text-gray-700">Input</h2>
          <VerifyForm onSubmit={run} loading={loading} />
          {error && (
            <div className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
              {error}
            </div>
          )}
        </div>
        <div>
          <h2 className="mb-4 text-sm font-semibold text-gray-700">Results</h2>
          {data ? (
            <ResultPanel result={data} />
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg border-2 border-dashed border-gray-200 text-sm text-gray-400">
              Submit a sample to see verification results
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
