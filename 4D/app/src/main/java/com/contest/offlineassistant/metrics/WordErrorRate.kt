package com.contest.offlineassistant.metrics

object WordErrorRate {

    // Вычисление Word Error Rate (WER) по алгоритму Левенштейна на уровне слов
    fun calculate(referenceText: String, hypothesisText: String): Double {
        val refWords = referenceText.lowercase().split(Regex("\\s+")).filter { it.isNotBlank() }
        val hypWords = hypothesisText.lowercase().split(Regex("\\s+")).filter { it.isNotBlank() }
        return calculate(refWords, hypWords)
    }

    fun calculate(reference: List<String>, hypothesis: List<String>): Double {
        if (reference.isEmpty()) {
            return if (hypothesis.isEmpty()) 0.0 else 1.0
        }
        if (hypothesis.isEmpty()) {
            return 1.0
        }

        val n = reference.size
        val m = hypothesis.size
        val dp = Array(n + 1) { IntArray(m + 1) }

        for (i in 0..n) dp[i][0] = i
        for (j in 0..m) dp[0][j] = j

        for (i in 1..n) {
            for (j in 1..m) {
                val cost = if (reference[i - 1] == hypothesis[j - 1]) 0 else 1
                dp[i][j] = minOf(
                    dp[i - 1][j] + 1,     // Удаление (Deletion)
                    dp[i][j - 1] + 1,     // Вставка (Insertion)
                    dp[i - 1][j - 1] + cost // Замена (Substitution)
                )
            }
        }

        val distance = dp[n][m].toDouble()
        return distance / n.toDouble()
    }
}
