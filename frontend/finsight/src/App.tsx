"use client";

import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import {
  ChevronDown,
  Info,
  Wallet,
  IndianRupee,
  CreditCard,
  ShieldCheck,
  Home,
  ShoppingCart,
  Car,
  HeartPulse,
  GraduationCap,
  Landmark,
  X,
  Cpu,
  Gauge,
  CheckCircle2,
  Activity,
  RefreshCw,
} from "lucide-react";

type FormState = {
  income: string;
  age: string;
  dependents: string;
  occupation: string;
  cityTier: string;
  monthlyEmi: string;
  tenureYears: string;
  minSavingsRate: string;
};

type PredictionResponse = {
  predicted_monthly_expense: number;
  expense_breakdown?: Record<string, number>;
  affordability: {
    verdict: string;
    reason: string;
    income: number;
    monthly_emi: number;
    tenure_years: number;
    total_emi_commitment: number;
    current_surplus: number;
    surplus_after_emi: number;
    required_monthly_buffer: number;
    emi_to_income_ratio: number;
  };
};

type ModelMetrics = {
  "Best Model": string;
  "Fit Status": string;
  "Train R2": number;
  "Test R2": number;
  "Generalization Gap": number;
  "Train RMSE": number;
  "Test RMSE": number;
  "Accuracy Percentage": number;
  "Within 10% Accuracy": number;
  "Within 15% Accuracy": number;
  MAE: number;
  RMSE: number;
  MAPE: number;
  "Outlier MAE": number;
  "Training Time": number;
  "Prediction Time": number;
  "Model Size (Bytes)": number;
  "Number of Features": number;
  "Dataset Size": number;
  "Outlier Counts"?: Record<string, number>;
};

type PageTab = "affordability" | "model";

const apiUrl =
  import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";

const initialForm: FormState = {
  income: "75000",
  age: "25",
  dependents: "2",
  occupation: "Engineer",
  cityTier: "Tier-1",
  monthlyEmi: "15000",
  tenureYears: "5",
  minSavingsRate: "20",
};

const formatMoney = (value: number) =>
  new Intl.NumberFormat("en-IN", {
    maximumFractionDigits: 0,
    style: "currency",
    currency: "INR",
  }).format(value);

export default function App() {
  const [activeTab, setActiveTab] = useState<PageTab>(() =>
    window.location.hash === "#model" ? "model" : "affordability"
  );
  const [form, setForm] = useState<FormState>(initialForm);
  const [result, setResult] =
    useState<PredictionResponse | null>(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [showInfo, setShowInfo] = useState(false);

  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [metricsError, setMetricsError] = useState("");
  const [metricsLoading, setMetricsLoading] = useState(false);

  const switchTab = (tab: PageTab) => {
    setActiveTab(tab);
    window.location.hash = tab === "model" ? "model" : "affordability";
  };

  useEffect(() => {
    const onHashChange = () => {
      setActiveTab(window.location.hash === "#model" ? "model" : "affordability");
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const loadMetrics = async () => {
    setMetricsLoading(true);
    setMetricsError("");
    try {
      const res = await fetch(`${apiUrl}/metrics`);
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail ?? "Unable to load model metrics");
      }
      setMetrics(payload);
    } catch (caughtError) {
      setMetricsError(
        caughtError instanceof Error
          ? caughtError.message
          : "Unable to reach the metrics service"
      );
    } finally {
      setMetricsLoading(false);
    }
  };

  useEffect(() => {
    if (activeTab === "model" && !metrics && !metricsLoading) {
      void loadMetrics();
    }
  }, [activeTab]);

  const resultCards = useMemo(() => {
    if (!result) {
      return [
        {
          label: "Monthly expense",
          title: "Awaiting",
          subtitle:
            "Submit your details to see your predicted monthly expense.",
          icon: Wallet,
        },
        {
          label: "Affordability",
          title: "Ready",
          subtitle:
            "Check whether the proposed EMI comfortably fits your income.",
          icon: ShieldCheck,
        },
        {
          label: "After EMI",
          title: "Configurable",
          subtitle:
            "Your remaining monthly surplus will appear here.",
          icon: IndianRupee,
        },
        {
          label: "EMI commitment",
          title: "Standby",
          subtitle:
            "See the total financial commitment for your selected tenure.",
          icon: CreditCard,
        },
      ];
    }

    return [
      {
        label: "Predicted expense",
        title: formatMoney(result.predicted_monthly_expense),
        subtitle:
          "Your expected monthly spending based on the ML model.",
        icon: Wallet,
      },
      {
        label: "Affordability verdict",
        title: result.affordability.verdict,
        subtitle: result.affordability.reason,
        icon: ShieldCheck,
      },
      {
        label: "Surplus after EMI",
        title: formatMoney(
          result.affordability.surplus_after_emi
        ),
        subtitle:
          "The amount left each month after paying the EMI.",
        icon: IndianRupee,
      },
      {
        label: "Total EMI commitment",
        title: formatMoney(
          result.affordability.total_emi_commitment
        ),
        subtitle: `Total amount you will pay over ${result.affordability.tenure_years} years.`,
        icon: CreditCard,
      },
    ];
  }, [result]);

  const updateField = (
    field: keyof FormState,
    value: string
  ) => {
    setForm((current) => ({
      ...current,
      [field]: value,
    }));
  };

  const handleSubmit = async (
    event: FormEvent<HTMLFormElement>
  ) => {
    event.preventDefault();

    setError("");
    setIsLoading(true);

    try {
      const response = await fetch(`${apiUrl}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          income: Number(form.income),
          age: Number(form.age),
          dependents: Number(form.dependents),
          occupation: form.occupation,
          city_tier: form.cityTier,
          monthly_emi: Number(form.monthlyEmi),
          tenure_years: Number(form.tenureYears),
          min_savings_rate:
            Number(form.minSavingsRate) / 100,
        }),
      });

      const payload = await response.json();

      if (!response.ok) {
        throw new Error(
          payload.detail ?? "Prediction failed"
        );
      }

      setResult(payload);
    } catch (caughtError) {
      setError(
        caughtError instanceof Error
          ? caughtError.message
          : "Unable to reach the prediction service"
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="min-h-screen bg-[#f7f7f8] font-sans text-[#151515] sm:px-6 lg:px-10">
      {/* Main workspace */}
      <div className="mx-auto min-h-[calc(100vh-48px)] max-w-[1280px] overflow-hidden bg-[#f7f7f8] ">
        {/* ================= TOP NAV ================= */}
        <header className="flex h-[76px] items-center justify-between px-6 sm:px-8 lg:px-10">
          {/* Logo */}
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-full bg-white shadow-sm">
              <div className="text-[25px] font-black tracking-[-4px]">
                F
              </div>
            </div>

            <div className="hidden text-[15px] font-semibold sm:block">
              Finsight
            </div>
          </div>
          
        </header>

        {/* ================= PAGE HEADING ================= */}
        <section className="relative overflow-hidden px-6 pb-0 pt-5 sm:px-10">
          {/* subtle blue glow similar to reference */}
          <div className="pointer-events-none absolute -top-28 left-1/2 h-64 w-[650px] -translate-x-1/2 rounded-full bg-[#a8c8f7] opacity-40 blur-[90px]" />

          <div className="relative">
            <div className="flex items-baseline gap-3 sm:gap-5">
              <h1 className="text-[36px] font-bold leading-none tracking-[-1.8px] sm:text-[40px]">
                Fix
              </h1>

              <span className="text-[36px] font-bold leading-none tracking-[-1.8px] text-[#c8c8c9] sm:text-[40px]">
                Your
              </span>

              <span className="text-[36px] font-bold leading-none tracking-[-1.8px] text-[#c8c8c9] sm:text-[40px]">
                Finances
              </span>
            </div>

            {/* Tabs */}
            <nav className="mt-5 flex gap-7 border-b border-[#e7e7e8]" aria-label="Main navigation">
              <button
                type="button"
                onClick={() => switchTab("affordability")}
                className={`relative pb-3 text-[12px] font-semibold transition ${
                  activeTab === "affordability"
                    ? "text-black"
                    : "text-[#888] hover:text-black"
                }`}
              >
                Affordability
                {activeTab === "affordability" && (
                  <span className="absolute bottom-[-1px] left-0 h-[2px] w-full bg-black" />
                )}
              </button>

              <button
                type="button"
                onClick={() => switchTab("model")}
                className={`relative pb-3 text-[12px] font-semibold transition ${
                  activeTab === "model"
                    ? "text-black"
                    : "text-[#888] hover:text-black"
                }`}
              >
                AI Model
                {activeTab === "model" && (
                  <span className="absolute bottom-[-1px] left-0 h-[2px] w-full bg-black" />
                )}
              </button>
            </nav>
          </div>
        </section>

        {/* ================= CONTENT ================= */}
        <div className="px-5 pb-7 pt-7 sm:px-10 sm:pt-9">
          {activeTab === "model" ? (
            <ModelInfoPage
              metrics={metrics}
              isLoading={metricsLoading}
              error={metricsError}
              onRefresh={() => void loadMetrics()}
              onBack={() => switchTab("affordability")}
            />
          ) : (
            <>
          {/* ================= INPUT SECTION ================= */}
          <form onSubmit={handleSubmit} className="mb-5">
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {/* Personal details card */}
              <div className="rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
                <div className="mb-5 flex items-start justify-between">
                  <div>
                    <h2 className="text-[18px] font-semibold">
                      Financial Profile
                    </h2>

                    <p className="mt-1 text-[11px] text-[#a0a0a0]">
                      Enter your personal and income details.
                    </p>
                  </div>

                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <InputField
                    label="Income"
                    value={form.income}
                    type="number"
                    min="1"
                    onChange={(value) =>
                      updateField("income", value)
                    }
                  />

                  <InputField
                    label="Age"
                    value={form.age}
                    type="number"
                    min="18"
                    max="100"
                    onChange={(value) =>
                      updateField("age", value)
                    }
                  />

                  <InputField
                    label="Dependents"
                    value={form.dependents}
                    type="number"
                    min="0"
                    max="4"
                    onChange={(value) =>
                      updateField("dependents", value)
                    }
                  />

                  <SelectField
                    label="Occupation"
                    value={form.occupation}
                    options={[
                      "Engineer",
                      "Professional",
                      "Self_Employed",
                      "Student",
                      "Retired",
                    ]}
                    onChange={(value) =>
                      updateField("occupation", value)
                    }
                  />

                  <SelectField
                    label="City tier"
                    value={form.cityTier}
                    options={[
                      "Tier-1",
                      "Tier-2",
                      "Tier-3",
                    ]}
                    onChange={(value) =>
                      updateField("cityTier", value)
                    }
                  />
                </div>
              </div>

              {/* EMI details card */}
              <div className="rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
                <div className="mb-5 flex items-start justify-between">
                  <div>
                    <h2 className="text-[18px] font-semibold">
                      EMI Planning
                    </h2>

                    <p className="mt-1 text-[11px] text-[#a0a0a0]">
                      Configure your proposed loan commitment.
                    </p>
                  </div>
                </div>

                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <InputField
                    label="Monthly EMI"
                    value={form.monthlyEmi}
                    type="number"
                    min="0"
                    onChange={(value) =>
                      updateField("monthlyEmi", value)
                    }
                  />

                  <InputField
                    label="Tenure (Years)"
                    value={form.tenureYears}
                    type="number"
                    min="1"
                    max="40"
                    onChange={(value) =>
                      updateField("tenureYears", value)
                    }
                  />

                  <InputField
                    label="Minimum buffer"
                    value={form.minSavingsRate}
                    type="number"
                    min="0"
                    max="90"
                    suffix="%"
                    onChange={(value) =>
                      updateField("minSavingsRate", value)
                    }
                  />

                  <div className="flex flex-col justify-end">
                    <div className="rounded-2xl bg-[#f7f7f8] px-4 py-3">
                      <p className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#a1a1a1]">
                        Current EMI ratio
                      </p>

                      <p className="mt-1 text-[18px] font-semibold">
                        {form.income && Number(form.income) > 0
                          ? `${(
                              (Number(form.monthlyEmi) /
                                Number(form.income)) *
                              100
                            ).toFixed(1)}%`
                          : "0%"}
                      </p>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Submit */}
            <div className="mt-5 flex flex-col items-center justify-center gap-3 sm:flex-row">
              <button
                type="button"
                onClick={() => setForm(initialForm)}
                className="rounded-full px-5 py-3 text-xs font-medium text-[#777] transition hover:bg-white hover:text-black"
              >
                Reset
              </button>

              <button
                type="submit"
                className="rounded-full bg-black px-7 py-3 text-xs font-semibold text-white shadow-[0_5px_15px_rgba(0,0,0,0.12)] transition hover:bg-[#242424] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-50"
                disabled={isLoading}
              >
                {isLoading
                  ? "Checking..."
                  : "Check affordability"}
              </button>
            </div>

            {error && (
              <p className="mt-3 text-center text-xs font-medium text-red-500">
                {error}
              </p>
            )}
          </form>

          {/* ================= RESULT CARDS ================= */}
          <section
            className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4"
            aria-live="polite"
          >
            {resultCards.map((card) => {
              const Icon = card.icon;
              const isVerdict = card.label === "Affordability verdict";
              const verdictTone =
                card.title === "Affordable"
                  ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                  : card.title === "Tight"
                    ? "bg-amber-50 text-amber-700 border-amber-200"
                    : "bg-rose-50 text-rose-700 border-rose-200";

              return (
                <article
                  key={card.label}
                  className="group relative flex min-h-[220px] flex-col overflow-hidden rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)] transition-all duration-300 hover:-translate-y-0.5 hover:shadow-[0_10px_30px_rgba(0,0,0,0.06)]"
                >
                  {/* Card heading */}
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <h2 className="text-[17px] font-semibold">
                        {card.label}
                      </h2>

                      <p className="mt-1 max-w-[210px] text-[11px] leading-relaxed text-[#a1a1a1]">
                        {card.label === "Predicted expense" ||
                        card.label === "Monthly expense"
                          ? "Your estimated monthly spending."
                          : card.label === "Affordability verdict" ||
                              card.label === "Affordability"
                            ? "Based on your current financial profile."
                            : card.label === "Surplus after EMI" ||
                                card.label === "After EMI"
                              ? "Available after monthly obligations."
                              : "Loan commitment across the selected tenure."}
                      </p>
                    </div>

                    {result && isVerdict && (
                      <span
                        className={`shrink-0 rounded-full border px-2.5 py-1 text-[10px] font-semibold ${verdictTone}`}
                      >
                        {card.title}
                      </span>
                    )}
                  </div>

                  {/* Card content */}
                  <div className="mt-auto">
                    <div className="mb-4 flex items-center gap-3">
                      <div className="flex h-9 w-9 items-center justify-center rounded-full bg-[#f4f4f5]">
                        <Icon
                          size={16}
                          strokeWidth={1.8}
                        />
                      </div>

                      <div className="h-px flex-1 bg-[#eeeeef]" />
                    </div>

                    <div className="max-w-[240px]">
                      <h3 className="text-[21px] font-semibold leading-tight tracking-[-0.5px]">
                        {card.title}
                      </h3>

                      <p className="mt-2 line-clamp-3 text-[11px] leading-relaxed text-[#929292]">
                        {card.subtitle}
                      </p>
                    </div>
                  </div>
                </article>
              );
            })}
          </section>

          {/* ================= DETAILED INSIGHTS & EXPENSE BREAKDOWN ================= */}
          {result && (
            <section className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-2">
              {/* Monthly Income Allocation */}
              <IncomeAllocationCard result={result} />

              {/* Individual Expense Breakdown */}
              <ExpenseBreakdownCard
                totalExpense={result.predicted_monthly_expense}
                breakdown={result.expense_breakdown}
              />
            </section>
          )}

          {/* ================= BOTTOM ACTIONS ================= */}
          <div className="mt-5 flex items-center justify-between">
            <button
              type="button"
              onClick={() => setShowInfo((prev) => !prev)}
              className="flex h-9 items-center gap-2 rounded-full bg-white px-3.5 text-[11px] font-medium text-[#555] shadow-sm transition hover:shadow-md"
              aria-label="Information"
            >
              <Info size={15} strokeWidth={1.8} />
              <span>How this works</span>
            </button>
          </div>

          {showInfo && (
            <div className="mt-3 rounded-[20px] border border-[#e8e8ea] bg-white p-5 text-[12px] leading-relaxed text-[#555] shadow-sm">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <h3 className="text-[13px] font-semibold text-[#151515]">
                    How FinSight estimates your budget
                  </h3>
                  <p className="mt-1.5">
                    FinSight looks at your income, city tier, family dependents,
                    age, and occupation to estimate realistic monthly living
                    expenses across housing, groceries, transport, insurance,
                    existing loans, and education. It then subtracts those
                    expenses and your proposed EMI from your income to check if
                    you still keep your target savings buffer.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowInfo(false)}
                  className="rounded-full p-1 text-[#888] hover:bg-[#f5f5f6] hover:text-black"
                  aria-label="Close information"
                >
                  <X size={15} />
                </button>
              </div>
            </div>
          )}
            </>
          )}
        </div>
      </div>
    </main>
  );
}

/* =========================================================
   REUSABLE INPUT COMPONENT
========================================================= */

type InputFieldProps = {
  label: string;
  value: string;
  type?: string;
  min?: string;
  max?: string;
  suffix?: string;
  onChange: (value: string) => void;
};

function InputField({
  label,
  value,
  type = "text",
  min,
  max,
  suffix,
  onChange,
}: InputFieldProps) {
  return (
    <label className="flex flex-col gap-2">
      <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#999]">
        {label}
      </span>

      <div className="relative">
        <input
          className={`w-full rounded-2xl border border-transparent bg-[#f5f5f6] px-4 py-3 text-[13px] font-medium text-[#181818] outline-none transition-all placeholder:text-[#aaa] focus:border-[#dedede] focus:bg-white ${
            suffix ? "pr-10" : ""
          }`}
          type={type}
          min={min}
          max={max}
          value={value}
          onChange={(event) =>
            onChange(event.target.value)
          }
        />

        {suffix && (
          <span className="absolute right-4 top-1/2 -translate-y-1/2 text-xs font-semibold text-[#999]">
            {suffix}
          </span>
        )}
      </div>
    </label>
  );
}

/* =========================================================
   REUSABLE SELECT COMPONENT
========================================================= */

type SelectFieldProps = {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
};

function SelectField({
  label,
  value,
  options,
  onChange,
}: SelectFieldProps) {
  return (
    <label className="flex flex-col gap-2">
      <span className="text-[10px] font-semibold uppercase tracking-[0.12em] text-[#999]">
        {label}
      </span>

      <div className="relative">
        <select
          className="w-full appearance-none rounded-2xl border border-transparent bg-[#f5f5f6] px-4 py-3 pr-10 text-[13px] font-medium text-[#181818] outline-none transition-all focus:border-[#dedede] focus:bg-white"
          value={value}
          onChange={(event) =>
            onChange(event.target.value)
          }
        >
          {options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>

        <ChevronDown
          size={15}
          className="pointer-events-none absolute right-4 top-1/2 -translate-y-1/2 text-[#777]"
        />
      </div>
    </label>
  );
}

/* =========================================================
   MONTHLY INCOME ALLOCATION CARD
========================================================= */

function IncomeAllocationCard({ result }: { result: PredictionResponse }) {
  const { income, monthly_emi, current_surplus, surplus_after_emi, required_monthly_buffer } =
    result.affordability;
  const expense = result.predicted_monthly_expense;
  const safeIncome = Math.max(income, 1);

  const expensePct = Math.min(100, (expense / safeIncome) * 100);
  const emiPct = Math.min(100 - expensePct, (monthly_emi / safeIncome) * 100);
  const surplusPct = Math.max(0, 100 - expensePct - emiPct);
  const bufferGap = surplus_after_emi - required_monthly_buffer;

  return (
    <article className="flex flex-col rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-[18px] font-semibold">Where your income goes</h2>
          <p className="mt-1 text-[11px] text-[#a0a0a0]">
            Monthly split across living costs, proposed EMI, and savings.
          </p>
        </div>
        <span className="rounded-full bg-[#f5f5f6] px-3 py-1 text-[11px] font-semibold text-[#333]">
          {((expense / safeIncome) * 100).toFixed(0)}% living costs
        </span>
      </div>

      {/* Stacked allocation bar */}
      <div className="mt-5 flex h-3.5 w-full overflow-hidden rounded-full bg-[#f1f1f3]">
        <div
          className="bg-[#18181b] transition-all duration-500"
          style={{ width: `${expensePct}%` }}
          title={`Living expenses: ${formatMoney(expense)}`}
        />
        <div
          className="bg-[#3b82f6] transition-all duration-500"
          style={{ width: `${emiPct}%` }}
          title={`Proposed EMI: ${formatMoney(monthly_emi)}`}
        />
        <div
          className="bg-emerald-500 transition-all duration-500"
          style={{ width: `${surplusPct}%` }}
          title={`Remaining surplus: ${formatMoney(Math.max(0, surplus_after_emi))}`}
        />
      </div>

      {/* Legend */}
      <div className="mt-3 flex flex-wrap gap-x-5 gap-y-2 text-[11px] text-[#666]">
        <div className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#18181b]" />
          <span>Living expenses ({formatMoney(expense)})</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-[#3b82f6]" />
          <span>Proposed EMI ({formatMoney(monthly_emi)})</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
          <span>Leftover ({formatMoney(Math.max(0, surplus_after_emi))})</span>
        </div>
      </div>

      {/* Plain-English breakdown tiles */}
      <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
            Before EMI
          </p>
          <p className="mt-1 text-[16px] font-semibold text-[#151515]">
            {formatMoney(current_surplus)}
          </p>
          <p className="mt-0.5 text-[10px] text-[#888]">Monthly room before loan</p>
        </div>

        <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
            Target Savings
          </p>
          <p className="mt-1 text-[16px] font-semibold text-[#151515]">
            {formatMoney(required_monthly_buffer)}
          </p>
          <p className="mt-0.5 text-[10px] text-[#888]">Your safety net goal</p>
        </div>

        <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
          <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
            Safety Cushion
          </p>
          <p
            className={`mt-1 text-[16px] font-semibold ${
              bufferGap >= 0 ? "text-emerald-600" : "text-amber-600"
            }`}
          >
            {bufferGap >= 0
              ? `+${formatMoney(bufferGap)}`
              : formatMoney(bufferGap)}
          </p>
          <p className="mt-0.5 text-[10px] text-[#888]">
            {bufferGap >= 0 ? "Above savings goal" : "Short of savings goal"}
          </p>
        </div>
      </div>
    </article>
  );
}

/* =========================================================
   INDIVIDUAL EXPENSE BREAKDOWN CARD
========================================================= */

const categoryIcons: Record<string, typeof Home> = {
  Rent: Home,
  Groceries: ShoppingCart,
  Transport: Car,
  Insurance: HeartPulse,
  "Loan Repayment": Landmark,
  Education: GraduationCap,
};

function ExpenseBreakdownCard({
  totalExpense,
  breakdown,
}: {
  totalExpense: number;
  breakdown?: Record<string, number>;
}) {
  const entries = Object.entries(breakdown ?? {}).filter(
    ([, amount]) => amount > 0
  );
  const safeTotal = Math.max(totalExpense, 1);

  return (
    <article className="flex flex-col rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-[18px] font-semibold">Estimated expense breakdown</h2>
          <p className="mt-1 text-[11px] text-[#a0a0a0]">
            Expected monthly split based on your city, household size, and profile.
          </p>
        </div>
        <span className="rounded-full bg-[#f5f5f6] px-3 py-1 text-[11px] font-semibold text-[#333]">
          {formatMoney(totalExpense)}
        </span>
      </div>

      {entries.length === 0 ? (
        <p className="mt-6 text-[12px] text-[#888]">
          Category breakdown unavailable for this prediction.
        </p>
      ) : (
        <div className="mt-5 space-y-3.5">
          {entries.map(([category, amount]) => {
            const Icon = categoryIcons[category] ?? Wallet;
            const share = Math.min(100, (amount / safeTotal) * 100);

            return (
              <div key={category} className="space-y-1.5">
                <div className="flex items-center justify-between text-[12px]">
                  <div className="flex items-center gap-2 font-medium text-[#222]">
                    <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[#f5f5f6] text-[#444]">
                      <Icon size={13} strokeWidth={1.8} />
                    </span>
                    <span>{category}</span>
                  </div>

                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-[#999]">
                      {share.toFixed(0)}%
                    </span>
                    <span className="font-semibold text-[#151515]">
                      {formatMoney(amount)}
                    </span>
                  </div>
                </div>

                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#f3f3f5]">
                  <div
                    className="h-full rounded-full bg-[#18181b] transition-all duration-500"
                    style={{ width: `${share}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </article>
  );
}

/* =========================================================
   AI MODEL INFORMATION PAGE
========================================================= */

function ModelInfoPage({
  metrics,
  isLoading,
  error,
  onRefresh,
  onBack,
}: {
  metrics: ModelMetrics | null;
  isLoading: boolean;
  error: string;
  onRefresh: () => void;
  onBack: () => void;
}) {
  if (isLoading && !metrics) {
    return (
      <div className="rounded-[25px] bg-white p-8 text-center text-[13px] text-[#777] shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
        Loading AI model metrics...
      </div>
    );
  }

  if (error && !metrics) {
    return (
      <div className="rounded-[25px] bg-white p-8 text-center shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
        <p className="text-[13px] font-medium text-red-500">{error}</p>
        <button
          type="button"
          onClick={onRefresh}
          className="mt-4 rounded-full bg-black px-5 py-2 text-xs font-semibold text-white hover:bg-[#242424]"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!metrics) return null;

  const modelSizeKb = (metrics["Model Size (Bytes)"] / 1024).toFixed(1);
  const summaryCards = [
    {
      label: "Active AI Model",
      title: metrics["Best Model"],
      subtitle: metrics["Fit Status"],
      icon: Cpu,
    },
    {
      label: "Overall Accuracy",
      title: `${metrics["Accuracy Percentage"].toFixed(2)}%`,
      subtitle: `${metrics["Within 15% Accuracy"].toFixed(1)}% of predictions are within 15% of actual spending.`,
      icon: CheckCircle2,
    },
    {
      label: "Fit Score (R²)",
      title: metrics["Test R2"].toFixed(4),
      subtitle: `Train R² ${metrics["Train R2"].toFixed(4)} with a ${metrics["Generalization Gap"].toFixed(4)} gap.`,
      icon: Gauge,
    },
    {
      label: "Average Error (MAE)",
      title: formatMoney(metrics.MAE),
      subtitle: `Typical prediction error across ${metrics["Dataset Size"].toLocaleString("en-IN")} profiles.`,
      icon: Activity,
    },
  ];

  const accuracyBars = [
    {
      label: "Overall Accuracy",
      value: metrics["Accuracy Percentage"],
      display: `${metrics["Accuracy Percentage"].toFixed(2)}%`,
    },
    {
      label: "Within 15% of Actual",
      value: metrics["Within 15% Accuracy"],
      display: `${metrics["Within 15% Accuracy"].toFixed(2)}%`,
    },
    {
      label: "Within 10% of Actual",
      value: metrics["Within 10% Accuracy"],
      display: `${metrics["Within 10% Accuracy"].toFixed(2)}%`,
    },
    {
      label: "Test R² Score",
      value: metrics["Test R2"] * 100,
      display: metrics["Test R2"].toFixed(4),
    },
    {
      label: "Train R² Score",
      value: metrics["Train R2"] * 100,
      display: metrics["Train R2"].toFixed(4),
    },
  ];

  return (
    <div className="space-y-5">
      {/* Header actions */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[18px] font-semibold">AI Model Performance</h2>
          <p className="mt-0.5 text-[11px] text-[#888]">
            Live evaluation metrics loaded from the trained model pipeline.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onBack}
            className="rounded-full bg-white px-4 py-2 text-xs font-medium text-[#555] shadow-sm transition hover:text-black"
          >
            Back to Calculator
          </button>
          <button
            type="button"
            onClick={onRefresh}
            disabled={isLoading}
            className="flex items-center gap-1.5 rounded-full bg-black px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-[#242424] disabled:opacity-50"
          >
            <RefreshCw size={13} className={isLoading ? "animate-spin" : ""} />
            <span>{isLoading ? "Refreshing..." : "Refresh"}</span>
          </button>
        </div>
      </div>

      {/* 4 Summary Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {summaryCards.map((card) => {
          const Icon = card.icon;
          return (
            <article
              key={card.label}
              className="flex min-h-[200px] flex-col rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)]"
            >
              <div className="flex items-start justify-between gap-2">
                <h3 className="text-[16px] font-semibold">{card.label}</h3>
                {card.label === "Active AI Model" && (
                  <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-700">
                    Well-Fitted
                  </span>
                )}
              </div>

              <div className="mt-auto">
                <div className="mb-4 flex items-center gap-3">
                  <div className="flex h-9 w-9 items-center justify-center rounded-full bg-[#f4f4f5]">
                    <Icon size={16} strokeWidth={1.8} />
                  </div>
                  <div className="h-px flex-1 bg-[#eeeeef]" />
                </div>
                <p className="text-[20px] font-semibold leading-tight tracking-[-0.4px]">
                  {card.title}
                </p>
                <p className="mt-2 text-[11px] leading-relaxed text-[#888]">
                  {card.subtitle}
                </p>
              </div>
            </article>
          );
        })}
      </section>

      {/* Detailed Scores & Training Details */}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <article className="rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
          <h3 className="text-[18px] font-semibold">Accuracy & Fit Scores</h3>
          <p className="mt-1 text-[11px] text-[#a0a0a0]">
            How closely the model matches real test-set spending patterns.
          </p>

          <div className="mt-5 space-y-4">
            {accuracyBars.map((item) => (
              <div key={item.label} className="space-y-1.5">
                <div className="flex items-center justify-between text-[12px]">
                  <span className="font-medium text-[#222]">{item.label}</span>
                  <span className="font-semibold text-[#151515]">
                    {item.display}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[#f3f3f5]">
                  <div
                    className="h-full rounded-full bg-[#18181b] transition-all duration-500"
                    style={{ width: `${Math.min(100, Math.max(0, item.value))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </article>

        <article className="rounded-[25px] bg-white p-6 shadow-[0_4px_18px_rgba(0,0,0,0.025)]">
          <h3 className="text-[18px] font-semibold">Training & Error Details</h3>
          <p className="mt-1 text-[11px] text-[#a0a0a0]">
            Dataset scale, speed, and error metrics from the latest run.
          </p>

          <div className="mt-5 grid grid-cols-2 gap-3">
            <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
                Dataset Size
              </p>
              <p className="mt-1 text-[16px] font-semibold">
                {metrics["Dataset Size"].toLocaleString("en-IN")} rows
              </p>
            </div>

            <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
                Input Features
              </p>
              <p className="mt-1 text-[16px] font-semibold">
                {metrics["Number of Features"]} inputs
              </p>
            </div>

            <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
                Test RMSE
              </p>
              <p className="mt-1 text-[16px] font-semibold">
                {formatMoney(metrics["Test RMSE"])}
              </p>
            </div>

            <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
                Outlier MAE
              </p>
              <p className="mt-1 text-[16px] font-semibold">
                {formatMoney(metrics["Outlier MAE"])}
              </p>
            </div>

            <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
                Training Time
              </p>
              <p className="mt-1 text-[16px] font-semibold">
                {metrics["Training Time"].toFixed(2)}s
              </p>
            </div>

            <div className="rounded-2xl bg-[#f7f7f8] p-3.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#999]">
                Model Size
              </p>
              <p className="mt-1 text-[16px] font-semibold">{modelSizeKb} KB</p>
            </div>
          </div>
        </article>
      </section>
    </div>
  );
}