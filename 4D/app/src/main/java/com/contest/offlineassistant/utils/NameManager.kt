package com.contest.offlineassistant.utils

import android.content.Context

object NameManager {
    private const val PREFS_NAME = "offline_assistant_prefs"
    private const val KEY_USER_NAME = "user_name"

    fun getUserName(context: Context): String? {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        return prefs.getString(KEY_USER_NAME, null)?.takeIf { it.isNotBlank() }
    }

    fun saveUserName(context: Context, name: String) {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        prefs.edit().putString(KEY_USER_NAME, name.trim()).apply()
    }
}
