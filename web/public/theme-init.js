// Тему ставим до первой отрисовки без inline-скрипта, запрещённого CSP.
(function () {
  try {
    var saved = localStorage.getItem('weak-signals:theme');
    document.documentElement.setAttribute('data-theme', saved === 'dark' ? 'dark' : 'light');
  } catch (e) {
    document.documentElement.setAttribute('data-theme', 'light');
  }
})();
