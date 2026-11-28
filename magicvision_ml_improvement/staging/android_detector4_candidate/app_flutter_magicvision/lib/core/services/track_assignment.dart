/// Maximum total valid IoU assignment, with dummy columns for unmatched objects.
/// No predicted box or distance is delivered: matches only identify current detections.
Map<int, int> assignTracks(
  List<List<double>> overlap, {
  double minimumIou = .3,
}) {
  if (overlap.isEmpty || overlap.first.isEmpty) return {};
  final n = overlap.length,
      tracks = overlap.first.length,
      m = tracks + overlap.length;
  if (overlap.any((row) => row.length != tracks)) {
    throw ArgumentError('Matriz IoU irregular');
  }
  final u = List<double>.filled(n + 1, 0), v = List<double>.filled(m + 1, 0);
  final p = List<int>.filled(m + 1, 0), way = List<int>.filled(m + 1, 0);
  double cost(int row, int col) {
    if (col >= tracks) return 0;
    final value = overlap[row][col];
    return value.isFinite && value >= minimumIou ? -value : 1;
  }

  for (var i = 1; i <= n; i++) {
    p[0] = i;
    var j0 = 0;
    final minv = List<double>.filled(m + 1, double.infinity);
    final used = List<bool>.filled(m + 1, false);
    do {
      used[j0] = true;
      final i0 = p[j0];
      var delta = double.infinity, j1 = 0;
      for (var j = 1; j <= m; j++) {
        if (used[j]) continue;
        final value = cost(i0 - 1, j - 1) - u[i0] - v[j];
        if (value < minv[j]) {
          minv[j] = value;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (var j = 0; j <= m; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      final j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }
  final matches = <int, int>{};
  for (var j = 1; j <= tracks; j++) {
    if (p[j] != 0 && overlap[p[j] - 1][j - 1] >= minimumIou) {
      matches[p[j] - 1] = j - 1;
    }
  }
  return matches;
}
