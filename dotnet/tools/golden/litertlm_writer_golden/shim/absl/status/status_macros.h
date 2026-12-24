#pragma once
#define ABSL_RETURN_IF_ERROR(e) do { ::absl::Status _s = (e); if (!_s.ok()) return _s; } while (0)
