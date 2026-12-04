# Desactiva QuickEdit SOLO en esta ventana de consola: si se hace clic en la ventana,
# Windows entra en modo "Seleccionar" y congela el programa que esta escribiendo.
$firma = @'
using System; using System.Runtime.InteropServices;
public static class ConsolaQE {
  [DllImport("kernel32.dll")] static extern IntPtr GetStdHandle(int h);
  [DllImport("kernel32.dll")] static extern bool GetConsoleMode(IntPtr h, out uint m);
  [DllImport("kernel32.dll")] static extern bool SetConsoleMode(IntPtr h, uint m);
  public static void Quitar() {
    IntPtr h = GetStdHandle(-10); uint m;
    if (GetConsoleMode(h, out m)) { SetConsoleMode(h, (m & ~0x0040u) | 0x0080u); }
  }
}
'@
try { Add-Type -TypeDefinition $firma -ErrorAction Stop; [ConsolaQE]::Quitar() } catch { }
