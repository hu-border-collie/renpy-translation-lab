"""Interactive WinUI 3 BreadcrumbBar with clickable parent segments."""
from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)


class BreadcrumbBar(QWidget):
    """Horizontal breadcrumb bar with chevron separators and persistent current label."""

    item_clicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("shell_breadcrumb_bar")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._items: list[tuple[str, str | None]] = []

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)

        # Keep a persistent non-clickable label for the current destination so
        # callers/tests holding MainWindow.shell_breadcrumb_label stay valid.
        self.current_label = QLabel("")
        self.current_label.setObjectName("shell_breadcrumb_label")
        self.current_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._layout.addWidget(self.current_label)
        self._layout.addStretch(1)

    def text(self) -> str:
        """Return the flattened `` / `` joined breadcrumb path."""
        return " / ".join(label for label, _target in self._items)

    def _clear_dynamic_items(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is None or widget is self.current_label:
                continue
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()

    def set_items(self, items: Sequence[tuple[str, str | None]]) -> None:
        """Replace breadcrumb segments; non-final items with targets are clickable."""
        normalized = [(str(label), target) for label, target in items if str(label)]
        self._items = normalized
        self._clear_dynamic_items()

        if not normalized:
            self.current_label.setText("")
            self._layout.addWidget(self.current_label)
            self._layout.addStretch(1)
            self.setAccessibleName("当前位置")
            return

        for label, target in normalized[:-1]:
            if target is not None:
                button = QPushButton(label)
                button.setObjectName("breadcrumb_item_btn")
                button.setFlat(True)
                button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
                button.setToolTip(f"跳转到 {label}")
                button.setAccessibleName(f"导航到 {label}")
                button.clicked.connect(
                    lambda _checked=False, route=target: self.item_clicked.emit(route)
                )
                self._layout.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
            else:
                segment = QLabel(label)
                segment.setObjectName("breadcrumb_segment_label")
                segment.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self._layout.addWidget(segment, 0, Qt.AlignmentFlag.AlignVCenter)

            chevron = QLabel("›")
            chevron.setObjectName("breadcrumb_chevron")
            chevron.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._layout.addWidget(chevron, 0, Qt.AlignmentFlag.AlignVCenter)

        final_label, _final_target = normalized[-1]
        self.current_label.setText(final_label)
        self._layout.addWidget(self.current_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self._layout.addStretch(1)
        self.setAccessibleName(f"当前位置：{self.text()}")
