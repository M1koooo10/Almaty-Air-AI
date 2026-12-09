package kz.almatyair.app;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.GeolocationPermissions;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.Collections;

/**
 * Almaty Air — сайт проекта (папка web/, лежит в APK) в WebView.
 *
 * Страница открывается с виртуального https-адреса appassets.androidplatform.net: так у неё обычный
 * https-origin (работают fetch, localStorage и геолокация), а файлы отдаются из APK.
 * Данные data/*.json приложение сначала пробует взять с опубликованного сайта (LIVE), затем — последнюю
 * сохранённую копию, затем — снимок, собранный в APK. Поэтому прогноз открывается и без сети.
 */
public class MainActivity extends Activity {
    private static final String HOST = "appassets.androidplatform.net";
    private static final String START = "https://" + HOST + "/index.html";
    /** Опубликованный сайт (GitHub Pages). Пока он недоступен, приложение показывает данные из APK. */
    private static final String LIVE = "https://m1koooo10.github.io/Almaty-Air-AI/";
    private static final int GEO_REQUEST = 1;

    private WebView web;
    private GeolocationPermissions.Callback geoCallback;
    private String geoOrigin;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        web = new WebView(this);
        setContentView(web);

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setGeolocationEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);

        web.setWebViewClient(new AssetClient());
        web.setWebChromeClient(new GeoChromeClient());

        if (state != null) {
            web.restoreState(state);
        } else {
            web.loadUrl(START);
        }
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        web.saveState(out);
    }

    @Override
    @SuppressWarnings("deprecation")
    public void onBackPressed() {
        if (web.canGoBack()) {
            web.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onDestroy() {
        web.destroy();
        super.onDestroy();
    }

    // ---------- файлы сайта и данные ----------

    private class AssetClient extends WebViewClient {
        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            Uri url = request.getUrl();
            if (HOST.equals(url.getHost())) {
                return false;
            }
            // внешние ссылки (Telegram-бот, OpenStreetMap, источники) — в браузере или нужном приложении
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, url));
            } catch (ActivityNotFoundException ignored) {
                // некуда открыть — просто остаёмся на странице
            }
            return true;
        }

        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            Uri url = request.getUrl();
            if (!HOST.equals(url.getHost())) {
                return null;  // CDN-библиотеки, шрифты и плитки карты грузятся из сети как обычно
            }
            String path = url.getPath() == null ? "" : url.getPath().replaceFirst("^/+", "");
            if (path.isEmpty()) {
                path = "index.html";
            }
            // в приложении нет FastAPI и не нужен service worker: сайт сам переходит на статические JSON
            if (path.startsWith("api/") || path.equals("sw.js")) {
                return notFound();
            }
            if (path.startsWith("data/") && path.endsWith(".json")) {
                return data(path);
            }
            return asset(path);
        }
    }

    /** Свежий файл с сайта → сохранённая копия → снимок из APK. */
    private WebResourceResponse data(String path) {
        File cached = new File(getFilesDir(), path);
        byte[] live = download(LIVE + path);
        if (live != null) {
            save(cached, live);
            return response(path, new ByteArrayInputStream(live));
        }
        if (cached.isFile()) {
            try {
                return response(path, new FileInputStream(cached));
            } catch (IOException ignored) {
                // повреждённая копия — берём снимок из APK
            }
        }
        return asset(path);
    }

    private WebResourceResponse asset(String path) {
        try {
            return response(path, getAssets().open(path));
        } catch (IOException e) {
            return notFound();
        }
    }

    private static byte[] download(String address) {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(address).openConnection();
            c.setConnectTimeout(4000);
            c.setReadTimeout(8000);
            c.setUseCaches(false);
            if (c.getResponseCode() != 200) {
                return null;
            }
            try (InputStream in = c.getInputStream(); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
                byte[] buf = new byte[16384];
                int n;
                while ((n = in.read(buf)) > 0) {
                    out.write(buf, 0, n);
                }
                return out.toByteArray();
            }
        } catch (IOException e) {
            return null;  // нет сети или сайт недоступен
        } finally {
            if (c != null) {
                c.disconnect();
            }
        }
    }

    private static void save(File file, byte[] bytes) {
        File dir = file.getParentFile();
        if (dir != null && !dir.isDirectory() && !dir.mkdirs()) {
            return;
        }
        File tmp = new File(file.getPath() + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(bytes);
        } catch (IOException e) {
            return;
        }
        if (!tmp.renameTo(file)) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    private static WebResourceResponse response(String path, InputStream body) {
        WebResourceResponse r = new WebResourceResponse(mime(path), "utf-8", body);
        r.setResponseHeaders(Collections.singletonMap("Cache-Control", "no-cache"));
        return r;
    }

    private static WebResourceResponse notFound() {
        return new WebResourceResponse("text/plain", "utf-8", 404, "Not Found",
                Collections.<String, String>emptyMap(), new ByteArrayInputStream(new byte[0]));
    }

    private static String mime(String path) {
        if (path.endsWith(".html")) return "text/html";
        if (path.endsWith(".js")) return "application/javascript";
        if (path.endsWith(".css")) return "text/css";
        if (path.endsWith(".json") || path.endsWith(".geojson")) return "application/json";
        if (path.endsWith(".webmanifest")) return "application/manifest+json";
        if (path.endsWith(".png")) return "image/png";
        if (path.endsWith(".svg")) return "image/svg+xml";
        return "application/octet-stream";
    }

    // ---------- геолокация для кнопки «Мой район» ----------

    private class GeoChromeClient extends WebChromeClient {
        @Override
        public void onGeolocationPermissionsShowPrompt(String origin, GeolocationPermissions.Callback callback) {
            if (hasLocation()) {
                callback.invoke(origin, true, false);
                return;
            }
            geoOrigin = origin;
            geoCallback = callback;
            requestPermissions(new String[]{
                    Manifest.permission.ACCESS_COARSE_LOCATION, Manifest.permission.ACCESS_FINE_LOCATION}, GEO_REQUEST);
        }
    }

    private boolean hasLocation() {
        return checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
                || checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED;
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(code, permissions, results);
        if (code == GEO_REQUEST && geoCallback != null) {
            geoCallback.invoke(geoOrigin, hasLocation(), false);
            geoCallback = null;
        }
    }
}
