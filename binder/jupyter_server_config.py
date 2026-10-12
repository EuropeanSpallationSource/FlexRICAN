# Allow https://flexrican.eu to embed the SunRISE Voila page in an iframe.
c = get_config()  # noqa

c.ServerApp.tornado_settings = {
    "headers": {
        # Default is "frame-ancestors 'self'", which blocks all embedding
        "Content-Security-Policy": "frame-ancestors 'self' https://flexrican.eu https://www.flexrican.eu"
    },
    # Cookies must also be sent inside a cross-site iframe, otherwise the
    # widgets (kernel connection) fail with 403
    "xsrf_cookie_kwargs": {"samesite": "None", "secure": True},
}
c.ServerApp.cookie_options = {"samesite": "None", "secure": True}
c.HubOAuth.cookie_options = {"samesite": "None", "secure": True}
