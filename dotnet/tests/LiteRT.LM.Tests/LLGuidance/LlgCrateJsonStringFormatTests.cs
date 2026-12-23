// Port of llguidance-1.9.1/tests/test_json_string_format.rs (rstest cases as xUnit InlineData; JSON values as JSON text, serialized
// with serde_json's rules by LlgTestUtils), over llg_test_utils' Phi-3.5 token env.

using Xunit;
using static LiteRT.LM.Tests.LLGuidance.LlgTestUtils;

namespace LiteRT.LM.Tests.LLGuidance;

public sealed class LlgCrateJsonStringFormatTests
{

    [Theory]
    [InlineData("1963-06-19T08:30:06.283185Z")]
    [InlineData("1963-06-19T08:30:06Z")]
    [InlineData("1985-04-12T23:20:50.52Z")]
    [InlineData("1996-12-19T16:39:57-08:00")]
    [InlineData("1990-12-31T23:59:60Z")]
    [InlineData("1990-12-31T15:59:60-08:00")]
    [InlineData("1937-01-01T12:00:27.87+00:20")]
    [InlineData("1963-06-19t08:30:06.283185z")]
    [InlineData("1990-12-31T15:59:50.123-08:00")]
    [InlineData("2020-01-31T23:59:59Z")]
    [InlineData("2020-04-30T12:00:00Z")]
    [InlineData("2020-02-29T00:00:00Z")]
    [InlineData("2020-01-01T00:00:00Z")]
    [InlineData("2020-06-15T10:00:00+23:59")]
    public void valid_date_time(string s)
    {
        var schema = """{"type": "string", "format": "date-time"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("1963-06-38T08:30:06.283185Z")]
    [InlineData("1998-12-31T23:59:61Z")]
    [InlineData("1990-02-31T15:59:59.123-08:00")]
    [InlineData("1990-12-31T15:59:59-24:00")]
    [InlineData("1963-06-19T08:30:06.28123+01:00Z")]
    [InlineData("1990-12-31T24:00:00Z")]
    [InlineData("1990-12-31T15:60:00Z")]
    [InlineData("1990-12-31T10:00:00+10:60")]
    [InlineData("06/19/1963 08:30:06 PST")]
    [InlineData("2013-350T01:01:01")]
    [InlineData("1963-6-19T08:30:06.283185Z")]
    [InlineData("1963-06-1T08:30:06.283185Z")]
    [InlineData("2020-04-31T12:00:00Z")]
    [InlineData("2020-13-01T00:00:00Z")]
    [InlineData("1963-06-1৪T00:00:00Z")]
    [InlineData("1963-06-11T0৪:00:00Z")]
    public void bad_date_time(string s)
    {
        var schema = """{"type": "string", "format": "date-time"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("08:30:06.283185Z")]
    [InlineData("08:30:06Z")]
    [InlineData("23:59:60Z")]
    [InlineData("23:20:50.52Z")]
    [InlineData("08:30:06+00:20")]
    [InlineData("08:30:06-08:00")]
    [InlineData("08:30:06z")]
    [InlineData("23:59:60+00:00")]
    [InlineData("01:29:60+01:30")]
    [InlineData("23:29:60+23:30")]
    [InlineData("15:59:60-08:00")]
    [InlineData("00:29:60-23:30")]
    [InlineData("00:00:00Z")]
    [InlineData("23:59:59Z")]
    public void valid_time(string s)
    {
        var schema = """{"type": "string", "format": "time"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("28:30:06.283185Z")]
    [InlineData("008:030:006Z")]
    [InlineData("8:3:6Z")]
    [InlineData("8:0030:6Z")]
    [InlineData("24:00:00Z")]
    [InlineData("00:60:00Z")]
    [InlineData("00:00:61Z")]
    [InlineData("01:02:03+24:00")]
    [InlineData("01:02:03+00:60")]
    [InlineData("01:02:03Z+00:30")]
    [InlineData("08:30:06 PST")]
    [InlineData("01:01:01,1111")]
    [InlineData("12:00:00")]
    [InlineData("12:00:00.52")]
    [InlineData("08:30:06#00:20")]
    [InlineData("ab:cd:ef")]
    [InlineData("1২:00:00Z")]
    [InlineData("08:30:06-8:000")]
    public void bad_time(string s)
    {
        var schema = """{"type": "string", "format": "time"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("1963-06-19")]
    [InlineData("2020-01-31")]
    [InlineData("2020-02-29")]
    [InlineData("2020-03-31")]
    [InlineData("2020-04-30")]
    [InlineData("2020-05-31")]
    [InlineData("2020-06-30")]
    [InlineData("2020-07-31")]
    [InlineData("2020-08-31")]
    [InlineData("2020-09-30")]
    [InlineData("2020-10-31")]
    [InlineData("2020-11-30")]
    [InlineData("2020-12-31")]
    public void valid_date(string s)
    {
        var schema = """{"type": "string", "format": "date"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("1963-13-19")]
    [InlineData("2020-01-32")]
    [InlineData("2020-02-30")]
    [InlineData("2020-04-31")]
    [InlineData("2020-06-31")]
    [InlineData("2020-09-31")]
    [InlineData("2020-11-31")]
    [InlineData("2020-13-01")]
    [InlineData("06/19/1963")]
    [InlineData("2013-350")]
    [InlineData("1998-1-20")]
    [InlineData("1998-01-1")]
    [InlineData("2020-00-01")]
    [InlineData("1963-06-1৪")]
    [InlineData("20230328")]
    [InlineData("2023-W01")]
    [InlineData("2023-W13-2")]
    [InlineData("2022W527")]
    public void bad_date(string s)
    {
        var schema = """{"type": "string", "format": "date"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("P1M")]
    [InlineData("P4DT12H30M5S")]
    [InlineData("P4Y")]
    [InlineData("PT0S")]
    [InlineData("P0D")]
    [InlineData("PT1M")]
    [InlineData("PT36H")]
    [InlineData("P1DT12H")]
    [InlineData("P2W")]
    [InlineData("P1Y2M3DT4H5M6S")]
    [InlineData("PT1H")]
    [InlineData("PT1S")]
    public void valid_duration(string s)
    {
        var schema = """{"type": "string", "format": "duration"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("P2D1Y")]
    [InlineData("PT1D")]
    [InlineData("4DT12H30M5S")]
    [InlineData("P")]
    [InlineData("P1YT")]
    [InlineData("PT")]
    [InlineData("P1D2H")]
    [InlineData("P2S")]
    [InlineData("P1Y2W")]
    [InlineData("P1")]
    [InlineData("P২Y")]
    public void bad_duration(string s)
    {
        var schema = """{"type": "string", "format": "duration"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("joe.bloggs@example.com")]
    [InlineData("te~st@example.com")]
    [InlineData("~test@example.com")]
    [InlineData("test~@example.com")]
    [InlineData("te.s.t@example.com")]
    [InlineData("joe.bloggs@[127.0.0.1]")]
    [InlineData("user+tag@example.com")]
    [InlineData("a@b.com")]
    public void valid_email(string s)
    {
        var schema = """{"type": "string", "format": "email"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("joe.bloggs@@example.com")]
    [InlineData("2962")]
    [InlineData(".test@example.com")]
    [InlineData("test.@example.com")]
    [InlineData("te..st@example.com")]
    [InlineData("joe.bloggs@invalid=domain.com")]
    [InlineData("joe.bloggs@[127.0.0.300]")]
    public void bad_email(string s)
    {
        var schema = """{"type": "string", "format": "email"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("hostnam3")]
    [InlineData("www.example.com")]
    [InlineData("hostname")]
    [InlineData("h0stn4me")]
    [InlineData("1host")]
    [InlineData("host-name")]
    [InlineData("abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijk.com")]
    [InlineData("a")]
    public void valid_hostname(string s)
    {
        var schema = """{"type": "string", "format": "hostname"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("hostnam3-")]
    [InlineData("")]
    [InlineData(".")]
    [InlineData(".example")]
    [InlineData("example.")]
    [InlineData("-hostname")]
    [InlineData("host_name")]
    [InlineData("abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijkl.com")]
    public void bad_hostname(string s)
    {
        var schema = """{"type": "string", "format": "hostname"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("192.168.0.1")]
    [InlineData("0.0.0.0")]
    [InlineData("255.255.255.255")]
    [InlineData("127.0.0.1")]
    [InlineData("1.2.3.4")]
    [InlineData("87.10.0.1")]
    public void valid_ipv4(string s)
    {
        var schema = """{"type": "string", "format": "ipv4"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("192.168.0.0.1")]
    [InlineData("256.256.256.256")]
    [InlineData("127.0")]
    [InlineData("0x7f000001")]
    [InlineData("2130706433")]
    [InlineData("087.10.0.1")]
    [InlineData("192.168.1.0/24")]
    [InlineData("1২7.0.0.1")]
    public void bad_ipv4(string s)
    {
        var schema = """{"type": "string", "format": "ipv4"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("::42:ff:1")]
    [InlineData("::1")]
    [InlineData("::abef")]
    [InlineData("::")]
    [InlineData("d6::")]
    [InlineData("1:d6::42")]
    [InlineData("1:2:3:4:5:6:7:8")]
    [InlineData("2001:0db8:85a3:0000:0000:8a2e:0370:7334")]
    [InlineData("fe80::1")]
    [InlineData("2001:db8::1")]
    public void valid_ipv6(string s)
    {
        var schema = """{"type": "string", "format": "ipv6"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("1:1:1:1:1:1:1:1:1:1:1:1:1:1:1:1")]
    [InlineData("12345::")]
    [InlineData("::abcef")]
    [InlineData("::laptop")]
    [InlineData(":2:3:4:5:6:7:8")]
    [InlineData("1:2:3:4:5:6:7:")]
    [InlineData("1::d6::42")]
    [InlineData("1:2:3:4:5:::8")]
    [InlineData("1:2:3:4:5:6:7")]
    [InlineData("1")]
    [InlineData("1:2:3:4:5:6:7:৪")]
    public void bad_ipv6(string s)
    {
        var schema = """{"type": "string", "format": "ipv6"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("2eb8aa08-AA98-11ea-B4Aa-73B441D16380")]
    [InlineData("2EB8AA08-AA98-11EA-B4AA-73B441D16380")]
    [InlineData("2eb8aa08-aa98-11ea-b4aa-73b441d16380")]
    [InlineData("00000000-0000-0000-0000-000000000000")]
    [InlineData("98d80576-482e-427f-8434-7f86890ab222")]
    [InlineData("99c17cbb-656f-564a-940f-1a4568f03487")]
    [InlineData("99c17cbb-656f-f64a-940f-1a4568f03487")]
    public void valid_uuid(string s)
    {
        var schema = """{"type": "string", "format": "uuid"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("2eb8-aa08-aa98-11ea-b4aa73b44-1d16380")]
    [InlineData("2eb8aa08-aa98-11ea-b4aa-73b441d1638")]
    [InlineData("2eb8aa08-aa98-11ea-73b441d16380")]
    [InlineData("2eb8aa08-aa98-11ea-b4ga-73b441d16380")]
    [InlineData("2eb8aa08aa9811eab4aa73b441d16380")]
    [InlineData("2eb8aa08aa98-11ea-b4aa73b441d16380")]
    [InlineData("2eb8aa08aa9811eab4aa73b441d16380----")]
    [InlineData("2eb8aa0-8aa98-11e-ab4aa7-3b441d16380")]
    public void bad_uuid(string s)
    {
        var schema = """{"type": "string", "format": "uuid"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("ftp://ftp.is.co.za/rfc/rfc1808.txt")]
    [InlineData("http://www.ietf.org/rfc/rfc2396.txt")]
    [InlineData("ldap://[2001:db8::7]/c=GB?objectClass?one")]
    [InlineData("mailto:John.Doe@example.com")]
    [InlineData("news:comp.infosystems.www.servers.unix")]
    [InlineData("tel:+1-816-555-1212")]
    [InlineData("telnet://192.0.2.16:80/")]
    [InlineData("urn:oasis:names:specification:docbook:dtd:xml:4.1.2")]
    [InlineData("http://example.com")]
    [InlineData("https://example.com/path/to/resource")]
    [InlineData("https://example.com?query=value")]
    [InlineData("https://example.com#section")]
    [InlineData("http://example.com:8080/")]
    [InlineData("ftp://user:pass@ftp.example.com/")]
    [InlineData("http://192.168.1.1/")]
    [InlineData("http://[::1]:8080/path")]
    [InlineData("https://example.com/path%20with%20spaces")]
    [InlineData("file:///path/to/file")]
    [InlineData("tel:+1-201-555-0123;ext=456")]
    [InlineData("http://[2001:0db8:85a3:0000:0000:8a2e:0370:7334]/")]
    [InlineData("http://[2001:db8:85a3::8a2e:370:7334]/")]
    [InlineData("http://[::1]/")]
    [InlineData("http://[::]/")]
    [InlineData("http://[2001:db8::1]:8080/path")]
    [InlineData("http://user:pass@[2001:db8::1]:8080/path/to/resource")]
    [InlineData("http://[v1.test]/")]
    [InlineData("ssh://git@github.com:22/user/repo.git")]
    [InlineData("git://github.com/user/repo.git")]
    [InlineData("svn://svn.example.com/repo/trunk")]
    [InlineData("sftp://user@host.example.com/path/to/file")]
    [InlineData("s3://bucket-name/key/path")]
    [InlineData("data:text/plain;base64,SGVsbG8=")]
    [InlineData("javascript:void(0)")]
    [InlineData("magnet:?xt=urn:btih:abc123")]
    [InlineData("redis://localhost:6379/0")]
    [InlineData("postgres://user:pass@localhost:5432/db")]
    [InlineData("mysql://user:pass@localhost:3306/db")]
    [InlineData("mongodb://localhost:27017/mydb")]
    [InlineData("amqp://user:pass@host:5672/vhost")]
    [InlineData("ws://example.com/socket")]
    [InlineData("wss://example.com/socket")]
    [InlineData("irc://irc.example.com:6667/channel")]
    [InlineData("xmpp:user@example.com")]
    [InlineData("sip:user@example.com")]
    [InlineData("sips:user@example.com:5061")]
    [InlineData("rtsp://media.example.com:554/stream")]
    [InlineData("spotify:track:4uLU6hMCjMI75M1A2tKUQC")]
    [InlineData("slack://channel?team=T123&id=C456")]
    [InlineData("vscode://file/path/to/file.txt")]
    [InlineData("x-custom-scheme://anything/goes/here")]
    [InlineData("git+ssh://git@github.com/user/repo.git")]
    [InlineData("coap+tcp://example.com/sensor")]
    [InlineData("ms-windows-store://pdp?productid=abc123")]
    [InlineData("https://user:pass@api.example.com:8443/v2/users/123/profile?name=John%20Doe&active=true&sort=desc#contact-info")]
    [InlineData("http://foo.bar/?baz=qux#quux")]
    [InlineData("http://foo.com/blah_(wikipedia)_blah#cite-1")]
    [InlineData("http://foo.bar/?q=Test%20URL-encoded%20stuff")]
    [InlineData("http://xn--nw2a.xn--j6w193g/")]
    [InlineData("http://-.~_!$&'()*+,;=:%40:80%2f::::::@example.com")]
    [InlineData("http://223.255.255.254")]
    public void valid_uri(string s)
    {
        var schema = """{"type": "string", "format": "uri"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("//example.com/path")]
    [InlineData("123://example.com")]
    [InlineData("http://example.com/%GG")]
    [InlineData("/path/to/resource")]
    [InlineData("http://example.com/path with spaces")]
    [InlineData("http://[:::]/")]
    [InlineData("http://2001:db8::1/")]
    [InlineData("http://[2001:db8:85a3:0000:0000:8a2e:0370:7334:extra]/")]
    [InlineData("\\\\WINDOWS\\fileshare")]
    [InlineData("abc")]
    [InlineData("http:// shouldfail.com")]
    [InlineData(":// should fail")]
    [InlineData("bar,baz:foo")]
    [InlineData("https://[@example.org/test.txt")]
    [InlineData("https://example.org/foobar\\.txt")]
    [InlineData("https://example.org/foobar<>.txt")]
    [InlineData("https://example.org/foobar{}.txt")]
    [InlineData("https://example.org/foobar^.txt")]
    [InlineData("https://example.org/foobar`.txt")]
    [InlineData("https://example.org/foo bar.txt")]
    [InlineData("https://example.org/foobar|.txt")]
    [InlineData("a@b://example.com")]
    [InlineData("://example.com")]
    [InlineData("http://example.com:abc/")]
    [InlineData("http://user@@example.com/")]
    [InlineData("http://[::1/path")]
    [InlineData("http://exa mple.com/")]
    [InlineData("http://example.com/%")]
    [InlineData("http://example.com/%a")]
    [InlineData("http://example.com/path\u0000")]
    [InlineData("http://example.com/\t")]
    public void bad_uri(string s)
    {
        var schema = """{"type": "string", "format": "uri"}""";
        JsonSchemaCheck(schema, JV(s), false);
    }

    [Theory]
    [InlineData("1998-12-31T23:58:60Z")]
    [InlineData("1998-12-31T22:59:60Z")]
    [InlineData("2021-02-29T12:00:00Z")]
    public void regex_accepts_but_invalid_date_time(string s)
    {
        var schema = """{"type": "string", "format": "date-time"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("22:59:60Z")]
    [InlineData("23:58:60Z")]
    [InlineData("12:30:60Z")]
    public void regex_accepts_but_invalid_time(string s)
    {
        var schema = """{"type": "string", "format": "time"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Theory]
    [InlineData("2021-02-29")]
    [InlineData("1900-02-29")]
    [InlineData("2100-02-29")]
    public void regex_accepts_but_invalid_date(string s)
    {
        var schema = """{"type": "string", "format": "date"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

    [Fact]
    public void regex_accepts_but_invalid_hostname()
    {
        var schema = """{"type": "string", "format": "hostname"}""";
        // Build a hostname >253 chars with valid per-label lengths (each <= 63)
        var a = new string('a', 50);
        var long_hostname = $"{a}.{a}.{a}.{a}.{a}.com";
        Assert.True(long_hostname.Length > 253, "Test hostname must exceed 253 chars");
        JsonSchemaCheck(schema, JV(long_hostname), true);
    }

    [Theory]
    [InlineData("Some string")]
    public void valid_unknown(string s)
    {
        var schema = """{"type": "string", "format": "unknown"}""";
        JsonSchemaCheck(schema, JV(s), true);
    }

}
